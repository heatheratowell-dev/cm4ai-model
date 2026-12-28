import argparse
import json
import os
import pickle
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn

H, P, POS, NEG = set("AILMFWV"), set("STNQYC"), set("KRH"), set("DE")
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
c_res = lambda aa: "H" if aa in H else ("P" if aa in P else ("+" if aa in POS else ("-" if aa in NEG else "X")))

def extract_15_clues_list(s):
    s = str(s).upper().strip()
    gram = "".join(c_res(a) for a in s)
    n = max(len(s), 1)
    net_charge = (sum(1 for a in s if a in POS) - sum(1 for a in s if a in NEG)) / n
    nterm_h = max((sum(1 for a in s[:30][i:i+8] if a in H) for i in range(max(len(s[:30])-7, 1))), default=0)
    pos_cluster = sum(1 for i in range(len(s)-4) if sum(a in POS for a in s[i:i+5]) >= 4)
    return [
        int(s.startswith("M")), pos_cluster, int(s.endswith(("KDEL", "HDEL"))),
        sum(1 for a in s[:30] if a in POS) - sum(1 for a in s[:30] if a in NEG),
        nterm_h,
        sum(1 for i in range(len(s)-2) if s[i] == "N" and s[i+1] != "P" and s[i+2] in ("S", "T")),
        sum(1 for i in range(len(s)-1) if s[i:i+2] in ("KR", "RR", "KK", "RK")),
        gram.count("HHH") / n, gram.count("PPP") / n, gram.count("+++") / n,
        (gram.count("HPH") + gram.count("PHP")) / n, net_charge,
        int(net_charge > 0.02), int(nterm_h >= 6), int(pos_cluster >= 1)
    ]

def extract_unet_features(s):
    s = str(s).upper().strip()
    gram = "".join(c_res(a) for a in s)
    n = max(len(s), 1)
    net_charge = (sum(1 for a in s if a in POS) - sum(1 for a in s if a in NEG)) / n
    nterm_h = max((sum(1 for a in s[:30][i:i+8] if a in H) for i in range(max(len(s[:30])-7, 1))), default=0)
    pos_cluster = sum(1 for i in range(len(s)-4) if sum(a in POS for a in s[i:i+5]) >= 4)
    clues_15 = [
        float(s.startswith("M")), min(pos_cluster / 5.0, 1.0), float(s.endswith(("KDEL", "HDEL"))),
        np.clip((sum(1 for a in s[:30] if a in POS) - sum(1 for a in s[:30] if a in NEG)) / 10.0, -1.0, 1.0),
        nterm_h / 8.0,
        min(sum(1 for i in range(len(s)-2) if s[i] == "N" and s[i+1] != "P" and s[i+2] in ("S", "T")) / 10.0, 1.0),
        min(sum(1 for i in range(len(s)-1) if s[i:i+2] in ("KR", "RR", "KK", "RK")) / 10.0, 1.0),
        gram.count("HHH") / n, gram.count("PPP") / n, gram.count("+++") / n,
        (gram.count("HPH") + gram.count("PHP")) / n, net_charge,
        float(net_charge > 0.02), float(nterm_h >= 6), float(pos_cluster >= 1)
    ]
    return np.array(clues_15 + [s.count(aa) / n for aa in AA_LIST], dtype=np.float32)

class ResConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.GroupNorm(8, out_c), nn.SiLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.GroupNorm(8, out_c), nn.SiLU()
        )
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
    def forward(self, x):
        return self.conv(x) + self.skip(x)

class FullChampionshipUNet(nn.Module):
    def __init__(self, feat_dim=35):
        super().__init__()
        self.enc1, self.enc2 = ResConvBlock(3, 64), ResConvBlock(64, 128)
        self.enc3, self.enc4 = ResConvBlock(128, 256), ResConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.seq_mlp = nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.bottleneck = ResConvBlock(512 + 128, 512)
        self.up4, self.dec4 = nn.ConvTranspose2d(512, 256, 2, stride=2), ResConvBlock(512, 256)
        self.up3, self.dec3 = nn.ConvTranspose2d(256, 128, 2, stride=2), ResConvBlock(256, 128)
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, stride=2), ResConvBlock(128, 64)
        self.out_conv = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Sigmoid())

    def forward(self, img, feats):
        e1 = self.enc1(img)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        s_emb = self.seq_mlp(feats)[:, :, None, None].expand(-1, -1, e4.shape[2], e4.shape[3])
        b = self.bottleneck(torch.cat([e4, s_emb], dim=1))
        d4 = self.dec4(torch.cat([self.up4(b), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        return self.out_conv(nn.functional.interpolate(d2, size=img.shape[2:], mode="bilinear", align_corners=False))

def read_fasta(fasta_path):
    with open(fasta_path, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith(">")]
    return "".join(lines).upper()

def generate_v4_hybrid(unet, v3_bundle, sequence, nuc_path, mt_path, er_path, out_path):
    nuc_pil = Image.open(nuc_path).convert("L")
    mt_pil  = Image.open(mt_path).convert("L")
    er_pil  = Image.open(er_path).convert("L")
    orig_size = nuc_pil.size

    nuc_full = np.array(nuc_pil, dtype=np.float32) / 255.0
    mt_full  = np.array(mt_pil, dtype=np.float32) / 255.0
    er_full  = np.array(er_pil, dtype=np.float32) / 255.0

    # 1. Neural U-Net prediction
    load_384 = lambda im: np.array(im.resize((384, 384), Image.BILINEAR), dtype=np.float32) / 255.0
    in_t = torch.tensor(np.stack([load_384(nuc_pil), load_384(mt_pil), load_384(er_pil)], axis=0))[None]
    ft_t = torch.tensor(extract_unet_features(sequence))[None]
    with torch.no_grad():
        pred_384 = unet(in_t, ft_t)[0, 0].numpy()
    unet_full = np.array(Image.fromarray((pred_384 * 255).astype(np.uint8)).resize(orig_size, Image.BILINEAR), dtype=np.float32) / 255.0

    # 2. 15-Clue Navigator gating & confocal texture polish
    X_v3 = np.hstack([v3_bundle["vectorizer"].transform([sequence]).toarray(), np.array([extract_15_clues_list(sequence)])])
    probs = {cls: v3_bundle["classifier"].predict_proba(X_v3)[i][0][1] for i, cls in enumerate(v3_bundle["binarizer"].classes_)}
    nuc_prob = max(probs.get("Nucleoplasm", 0.0), probs.get("Nucleoli", 0.0))

    if nuc_prob < 0.35:
        unet_full = unet_full * np.clip(1.0 - 1.35 * nuc_full, 0.0, 1.0)

    cyto_zone = np.clip(0.6 * er_full + 0.4 * mt_full - 1.2 * nuc_full, 0.0, 1.0)
    rng = np.random.default_rng(abs(hash(sequence)) % (2**32))
    fine_grain = rng.normal(loc=1.0, scale=0.28, size=unet_full.shape).astype(np.float32)
    pinpricks = (rng.random(unet_full.shape) > 0.985).astype(np.float32)
    pinpricks_blur = np.array(
        Image.fromarray((pinpricks * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.8)),
        dtype=np.float32
    ) / 255.0 * 2.6

    base_signal = np.power(np.clip(unet_full, 0.0, 1.0), 1.45) * (0.55 + 0.75 * er_full)
    textured_cyto = cyto_zone * 0.22 * np.clip(fine_grain, 0.2, 1.8)
    vesicular_dots = pinpricks_blur * (cyto_zone > 0.06)
    camera_floor = rng.uniform(0.01, 0.045, size=unet_full.shape).astype(np.float32)

    final_img = np.clip(base_signal + textured_cyto + vesicular_dots + camera_floor, 0.0, 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray((final_img * 255.0).astype(np.uint8), mode="L").save(out_path)

def main():
    parser = argparse.ArgumentParser(description="v4 Hybrid Championship U-Net + 15-Clue Predictor")
    parser.add_argument("--inputs-manifest", help="Path to WDL inputs JSON manifest")
    parser.add_argument("--weights", default="/opt/model/kolf_v4_championship_unet.pt")
    parser.add_argument("--output", default="predictions")
    args, unknown = parser.parse_known_args()

    unet_path = args.weights if os.path.exists(args.weights) else "/opt/model/kolf_v4_championship_unet.pt"
    v3_path = "/opt/model/kolf_15clue_model_v3.pkl" if os.path.exists("/opt/model/kolf_15clue_model_v3.pkl") else "kolf_15clue_model_v3.pkl"

    unet = FullChampionshipUNet(feat_dim=35)
    import zipfile, io
    if zipfile.is_zipfile(unet_path):
        with zipfile.ZipFile(unet_path, "r") as zf:
            sd = torch.load(io.BytesIO(zf.read("weights.pt")), map_location="cpu")
    else:
        sd = torch.load(unet_path, map_location="cpu")
    unet.load_state_dict({k: v.float() for k, v in sd.items()})
    unet.eval()

    with open(v3_path, "rb") as f:
        v3_bundle = pickle.load(f)

    if args.inputs_manifest:
        os.makedirs(args.output, exist_ok=True)
        with open(args.inputs_manifest, "r") as f:
            items = json.load(f)
        for item in items:
            seq = read_fasta(item["fasta_file"])
            out_file = os.path.join(args.output, f"{item['prediction_id']}.png")
            generate_v4_hybrid(unet, v3_bundle, seq, item["nucleus_image"], item["microtubules_image"], item["er_image"], out_file)
            print(f"Saved v4 prediction: {out_file}")
    elif len(unknown) >= 6:
        fasta_f, nuc_f, mt_f, er_f, w_f, out_f = unknown[:6]
        if os.path.exists(w_f) and w_f.endswith(".pt"):
            import zipfile, io
    if zipfile.is_zipfile(w_f):
        with zipfile.ZipFile(w_f, "r") as zf:
            sd = torch.load(io.BytesIO(zf.read("weights.pt")), map_location="cpu")
    else:
        sd = torch.load(w_f, map_location="cpu")
    unet.load_state_dict({k: v.float() for k, v in sd.items()})
            unet.eval()
        seq = read_fasta(fasta_f)
        generate_v4_hybrid(unet, v3_bundle, seq, nuc_f, mt_f, er_f, out_f)
        print(f"Saved single v4 prediction: {out_f}")

if __name__ == "__main__":
    main()
