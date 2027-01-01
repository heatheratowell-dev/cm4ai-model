import argparse
import json
import os
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

H, P, POS, NEG = set("AILMFWV"), set("STNQYC"), set("KRH"), set("DE")
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
c_res = lambda aa: "H" if aa in H else ("P" if aa in P else ("+" if aa in POS else ("-" if aa in NEG else "X")))

def score_surface_vs_intent_v5(seq):
    s = str(seq).upper()
    n = max(len(s), 1)
    term_zone = s[:60] + s[-120:]
    nls_hits = sum(1 for i in range(max(len(term_zone) - 5, 0))
                   if sum(1 for a in term_zone[i:i+6] if a in "KR") >= 4)
    surface_score = min(1.0, nls_hits / 8.0)

    core = s[60:-120] if n > 200 else s
    c_len = max(len(core), 1)
    hydro = set("LIVMF")
    nes_hits = sum(1 for i in range(max(c_len - 8, 0))
                   if core[i] in hydro and (core[i+3] in hydro or core[i+4] in hydro)
                   and core[i+6] in hydro and core[i+8] in hydro)
    zn_hits = sum(1 for i in range(max(c_len - 4, 0)) if core[i] == 'C' and core[i+3] == 'C')

    net_export = max(0.0, (nes_hits * 12.0 - zn_hits * 5.0) / c_len)
    return float(np.clip(net_export * 12.0 * (1.0 + surface_score), 0.0, 1.0))

class Block(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1), nn.GroupNorm(8, oc), nn.SiLU(),
            nn.Conv2d(oc, oc, 3, padding=1), nn.GroupNorm(8, oc), nn.SiLU()
        )
    def forward(self, x):
        return self.net(x)

class ESMClueUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = Block(3, 32), Block(32, 64), Block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.mlp = nn.Sequential(nn.Linear(355, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.bot = Block(128 + 64, 128)
        self.u2, self.d2 = nn.ConvTranspose2d(128, 64, 2, stride=2), Block(192, 64)
        self.u1, self.d1 = nn.ConvTranspose2d(64, 32, 2, stride=2), Block(96, 32)
        self.out = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())
    def forward(self, img, ft):
        e1 = self.e1(img)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        p3 = self.pool(e3)
        emb = self.mlp(ft)[:, :, None, None].expand(-1, -1, p3.shape[2], p3.shape[3])
        b = self.bot(torch.cat([p3, emb], dim=1))
        d2 = self.d2(torch.cat([self.u2(b), e3], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e2], dim=1))
        return self.out(nn.functional.interpolate(d1, size=img.shape[2:], mode="bilinear", align_corners=False))

@torch.no_grad()
def get_355_features(s, tokenizer, esm_model):
    s = str(s).upper().strip()
    inputs = tokenizer(s[:1022], return_tensors="pt", truncation=True)
    out = esm_model(**inputs).last_hidden_state[0, 1:-1]
    esm_emb = out.mean(dim=0).numpy().astype(np.float32) if out.shape[0] > 0 else np.zeros(320, dtype=np.float32)
    gram = "".join(c_res(a) for a in s)
    n = max(len(s), 1)
    net_charge = (sum(1 for a in s if a in POS) - sum(1 for a in s if a in NEG)) / n
    nterm_h = max((sum(1 for a in s[:30][i:i+8] if a in H) for i in range(max(len(s[:30])-7, 1))), default=0)
    pos_cluster = sum(1 for i in range(len(s)-4) if sum(a in POS for a in s[i:i+5]) >= 4)
    clues_15 = [
        float(s.startswith("M")), min(pos_cluster / 5.0, 1.0), float(s.endswith(("KDEL", "HDEL"))),
        np.clip((sum(1 for a in s[:30] if a in POS) - sum(1 for a in s[:30] if a in NEG)) / 10.0, -1.0, 1.0),
        nterm_h / 8.0, min(sum(1 for i in range(len(s)-2) if s[i] == "N" and s[i+1] != "P" and s[i+2] in ("S", "T")) / 10.0, 1.0),
        min(sum(1 for i in range(len(s)-1) if s[i:i+2] in ("KR", "RR", "KK", "RK")) / 10.0, 1.0),
        gram.count("HHH") / n, gram.count("PPP") / n, gram.count("+++") / n,
        (gram.count("HPH") + gram.count("PHP")) / n, net_charge,
        float(net_charge > 0.02), float(nterm_h >= 6), float(pos_cluster >= 1)
    ]
    return np.concatenate([esm_emb, np.array(clues_15 + [s.count(aa) / n for aa in AA_LIST], dtype=np.float32)], axis=0)

def read_fasta(fasta_path):
    with open(fasta_path, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith(">")]
    return "".join(lines).upper()

def generate_v6(unet, tokenizer, esm_model, seq, nuc_path, mt_path, er_path, out_path):
    nuc_p = Image.open(nuc_path).convert("L")
    mt_p  = Image.open(mt_path).convert("L")
    er_p  = Image.open(er_path).convert("L")
    nuc_f, mt_f, er_f = [np.array(im, dtype=np.float32) / 255.0 for im in (nuc_p, mt_p, er_p)]

    ld = lambda im: np.array(im.resize((160, 160), Image.BILINEAR), dtype=np.float32) / 255.0
    x_in = torch.tensor(np.stack([ld(nuc_p), ld(mt_p), ld(er_p)], axis=0))[None]
    ft_355 = get_355_features(seq, tokenizer, esm_model)

    with torch.no_grad():
        pr = unet(x_in, torch.tensor(ft_355)[None])[0, 0].numpy()

    unet_up = np.array(Image.fromarray((pr * 255).astype(np.uint8)).resize(nuc_p.size, Image.BICUBIC), dtype=np.float32) / 255.0
    rng = np.random.default_rng(abs(hash(seq)) % (2**32))
    fine_grain = rng.normal(loc=1.0, scale=0.25, size=unet_up.shape).astype(np.float32)
    pinpricks = (rng.random(unet_up.shape) > 0.985).astype(np.float32)
    pin_blur = np.array(Image.fromarray((pinpricks * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32) / 255.0 * 2.0

    # Surface vs. Internal Intent (V5 Decknamen Override)
    pos_cluster_norm = ft_355[321]
    dibasic_norm     = ft_355[326]
    surface_nuc_zip  = np.clip(0.55 * pos_cluster_norm + 0.45 * dibasic_norm, 0.0, 1.0)
    override_w       = score_surface_vs_intent_v5(seq)
    nuc_zip_strength = surface_nuc_zip * (1.0 - 0.85 * override_w)

    nuc_mask = (nuc_f > 0.18).astype(np.float32)
    current_nuc_brightness = (unet_up * nuc_mask).sum() / (nuc_mask.sum() + 1e-6)
    needed_fill = max(0.0, (0.50 * nuc_zip_strength) - current_nuc_brightness)

    nuc_grain = rng.normal(loc=1.0, scale=0.28, size=unet_up.shape).astype(np.float32)
    new_nuc_fill = needed_fill * np.power(nuc_f, 0.72) * np.clip(nuc_grain, 0.35, 1.65)
    new_base = np.clip(unet_up + new_nuc_fill, 0.0, 1.0)

    if nuc_zip_strength < 0.28:
        cyto_raw = np.clip(0.65 * er_f + 0.35 * mt_f, 0.0, 1.0)
        cyto_wide = np.array(Image.fromarray((cyto_raw * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=np.float32) / 255.0
        grape_pouches = np.clip(0.52 + 1.55 * (cyto_raw - 0.55 * cyto_wide), 0.15, 1.50)
        nuc_cutout = np.clip(1.0 - 0.94 * np.power(nuc_f, 0.85), 0.06, 1.0)
        new_base = new_base * grape_pouches * nuc_cutout * 1.28

    cell_presence = np.clip(nuc_f * 1.4 + er_f * 0.9 + mt_f * 0.6, 0.0, 1.0)
    bg_clean = np.clip((cell_presence - 0.10) / 0.25, 0.0, 1.0)
    new_base = new_base * bg_clean

    c_boost = np.power(np.clip(new_base - 0.02, 0.0, 1.0) / 0.98, 1.18)
    img_all3 = np.clip(
        c_boost * (0.78 + 0.52 * np.maximum(er_f, nuc_f * 0.90)) * np.clip(fine_grain, 0.30, 1.70)
        + pin_blur * (new_base > 0.16) * 0.65
        + rng.uniform(0.0, 0.012, unet_up.shape),
        0.0, 1.0
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray((img_all3 * 255.0).astype(np.uint8), mode="L").save(out_path)

def main():
    parser = argparse.ArgumentParser(description="v6_plus + v5 Surface-vs-Intent Championship Predictor")
    parser.add_argument("--inputs-manifest", help="Path to WDL inputs JSON manifest")
    parser.add_argument("--weights", default="/opt/model/kolf_v6_plus_esm_unet.pt")
    parser.add_argument("--output", default="predictions")
    args, unknown = parser.parse_known_args()

    w_path = args.weights if os.path.exists(args.weights) else "kolf_v6_plus_esm_unet.pt"
    unet = ESMClueUNet()
    unet.load_state_dict(torch.load(w_path, map_location="cpu"))
    unet.eval()

    esm_dir = "/opt/model/esm2_cache" if os.path.exists("/opt/model/esm2_cache") else "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(esm_dir)
    esm_model = AutoModel.from_pretrained(esm_dir).eval()

    if args.inputs_manifest:
        os.makedirs(args.output, exist_ok=True)
        with open(args.inputs_manifest, "r") as f:
            items = json.load(f)
        for item in items:
            seq = read_fasta(item["fasta_file"])
            out_file = os.path.join(args.output, f"{item['prediction_id']}.png")
            generate_v6(unet, tokenizer, esm_model, seq, item["nucleus_image"], item["microtubules_image"], item["er_image"], out_file)
            print(f"Saved prediction: {out_file}")
    elif len(unknown) >= 6:
        fasta_f, nuc_f, mt_f, er_f, w_f, out_f = unknown[:6]
        if os.path.exists(w_f) and w_f.endswith(".pt"):
            unet.load_state_dict(torch.load(w_f, map_location="cpu"))
            unet.eval()
        seq = read_fasta(fasta_f)
        generate_v6(unet, tokenizer, esm_model, seq, nuc_f, mt_f, er_f, out_f)
        print(f"Saved single prediction: {out_f}")

if __name__ == "__main__":
    main()
