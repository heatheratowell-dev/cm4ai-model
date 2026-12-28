import argparse
import json
import os
import pickle
import numpy as np
from PIL import Image, ImageFilter

H, P, POS, NEG = set("AILMFWV"), set("STNQYC"), set("KRH"), set("DE")
c_res = lambda aa: "H" if aa in H else ("P" if aa in P else ("+" if aa in POS else ("-" if aa in NEG else "X")))

def extract_15_clues(s):
    s = str(s).upper().strip()
    gram = "".join(c_res(a) for a in s)
    n = max(len(s), 1)
    net_charge = (sum(1 for a in s if a in POS) - sum(1 for a in s if a in NEG)) / n
    nterm_h = max((sum(1 for a in s[:30][i:i+8] if a in H) for i in range(max(len(s[:30])-7, 1))), default=0)
    pos_cluster = sum(1 for i in range(len(s)-4) if sum(a in POS for a in s[i:i+5]) >= 4)
    return [
        int(s.startswith("M")),
        pos_cluster,
        int(s.endswith(("KDEL", "HDEL"))),
        sum(1 for a in s[:30] if a in POS) - sum(1 for a in s[:30] if a in NEG),
        nterm_h,
        sum(1 for i in range(len(s)-2) if s[i] == "N" and s[i+1] != "P" and s[i+2] in ("S", "T")),
        sum(1 for i in range(len(s)-1) if s[i:i+2] in ("KR", "RR", "KK", "RK")),
        gram.count("HHH") / n,
        gram.count("PPP") / n,
        gram.count("+++") / n,
        (gram.count("HPH") + gram.count("PHP")) / n,
        net_charge,
        int(net_charge > 0.02),
        int(nterm_h >= 6),
        int(pos_cluster >= 1)
    ]

def read_fasta(fasta_path):
    with open(fasta_path, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith(">")]
    return "".join(lines).upper()

def generate_v3_prediction(bundle, sequence, nuc_path, mt_path, er_path, out_path):
    vec = bundle["vectorizer"]
    mlb = bundle["binarizer"]
    clf = bundle["classifier"]

    X = np.hstack([vec.transform([sequence]).toarray(), np.array([extract_15_clues(sequence)])])
    probs = {cls: clf.predict_proba(X)[i][0][1] for i, cls in enumerate(mlb.classes_)}

    nuc_img = Image.open(nuc_path).convert("L")
    mt_img = Image.open(mt_path).convert("L")
    er_img = Image.open(er_path).convert("L")

    nuc = np.array(nuc_img, dtype=np.float32) / 255.0
    mt = np.array(mt_img, dtype=np.float32) / 255.0
    er = np.array(er_img, dtype=np.float32) / 255.0

    # 1. Soft cytoplasmic & perinuclear base
    er_soft = np.array(er_img.filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32) / 255.0
    mt_soft = np.array(mt_img.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32) / 255.0
    cyto_fill = np.clip(0.55 * er_soft + 0.45 * mt_soft - 0.5 * nuc, 0.0, 1.0)

    # 2. Organelle-specific textures (Realism upgrade)
    # Nucleoli: bright dense spots inside the nucleus
    nucleoli_spots = np.where(nuc > 0.65, np.clip((nuc - 0.65) * 2.8, 0.0, 1.0), 0.0)
    # Vesicles / Mitochondria: fine speckled puncta masked to the cytoplasmic zone
    rng = np.random.default_rng(abs(hash(sequence)) % (2**32))
    speckles = (rng.random(nuc.shape) > 0.94).astype(np.float32)
    speckle_img = Image.fromarray((speckles * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.2))
    puncta = (np.array(speckle_img, dtype=np.float32) / 255.0) * (cyto_fill > 0.08) * 2.2

    # 3. Compartment routing weights from 100-protein KOLF2.1J model
    w_nuc = probs.get("Nucleoplasm", 0.0)
    w_nli = probs.get("Nucleoli", 0.0)
    w_er = probs.get("Endoplasmic reticulum", 0.0) + probs.get("Golgi apparatus", 0.0)
    w_ves = probs.get("Vesicles", 0.0) + probs.get("Mitochondria", 0.0)
    w_cyto = probs.get("Cytosol", 0.0)
    w_mem = probs.get("Plasma membrane", 0.0) + probs.get("Cell Junctions", 0.0)

    total = max(w_nuc + w_nli + w_er + w_ves + w_cyto + w_mem, 1e-6)
    pred = (
        (w_nuc / total) * nuc +
        (w_nli / total) * (0.35 * nuc + 0.65 * nucleoli_spots) +
        (w_er / total) * (0.7 * er + 0.3 * er_soft) +
        (w_ves / total) * np.clip(0.65 * cyto_fill + 0.45 * puncta, 0.0, 1.0) +
        (w_cyto / total) * (0.75 * cyto_fill + 0.25 * mt) +
        (w_mem / total) * mt
    )

    # 4. Natural cell-to-cell expression variability & camera grain (Variability upgrade)
    var_map = np.array(
        Image.fromarray((rng.uniform(0.75, 1.25, size=(max(nuc.shape[0]//64, 4), max(nuc.shape[1]//64, 4))) * 255).astype(np.uint8))
        .resize((nuc.shape[1], nuc.shape[0]), resample=Image.BILINEAR),
        dtype=np.float32
    ) / 255.0 * 1.4
    pred = pred * np.clip(var_map, 0.72, 1.28)
    pred = np.clip(pred * 1.15, 0.0, 1.0)

    pred_uint8 = (pred * 255.0).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(pred_uint8, mode="L").save(out_path)

def main():
    parser = argparse.ArgumentParser(description="15-Clue Structural Protein Localization Predictor v3")
    parser.add_argument("--inputs-manifest", help="Path to WDL inputs JSON manifest")
    parser.add_argument("--weights", default="/opt/model/kolf_15clue_model_v3.pkl", help="Path to kolf_15clue_model_v3.pkl")
    parser.add_argument("--output", default="predictions", help="Output directory for predicted PNGs")
    args, unknown = parser.parse_known_args()

    weights_path = args.weights if os.path.exists(args.weights) else "kolf_15clue_model_v3.pkl"
    with open(weights_path, "rb") as f:
        bundle = pickle.load(f)

    if args.inputs_manifest:
        os.makedirs(args.output, exist_ok=True)
        with open(args.inputs_manifest, "r") as f:
            items = json.load(f)
        for item in items:
            pred_id = item["prediction_id"]
            seq = read_fasta(item["fasta_file"])
            out_file = os.path.join(args.output, f"{pred_id}.png")
            generate_v3_prediction(
                bundle, seq, item["nucleus_image"], item["microtubules_image"], item["er_image"], out_file
            )
            print(f"Saved v3 prediction: {out_file}")
    elif len(unknown) >= 6:
        fasta_f, nuc_f, mt_f, er_f, w_f, out_f = unknown[:6]
        with open(w_f, "rb") as f:
            bundle = pickle.load(f)
        seq = read_fasta(fasta_f)
        generate_v3_prediction(bundle, seq, nuc_f, mt_f, er_f, out_f)
        print(f"Saved single v3 prediction: {out_f}")

if __name__ == "__main__":
    main()
