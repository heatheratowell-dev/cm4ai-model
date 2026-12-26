import sys
import joblib
import numpy as np
from PIL import Image

HYDROPHOBIC = set("AILMFWV")
POLAR = set("STNQYC")
POSITIVE = set("KRH")
NEGATIVE = set("DE")

def classify_residue(aa):
    if aa in HYDROPHOBIC: return "H"
    if aa in POLAR: return "P"
    if aa in POSITIVE: return "+"
    if aa in NEGATIVE: return "-"
    return "X"

def extract_four_part_features(seq):
    seq = str(seq).upper().strip()
    n = max(len(seq), 1)
    n_term = seq[:30]
    has_start_met = int(seq.startswith("M"))
    nls_basic_cluster = sum(1 for i in range(len(seq) - 4) if sum(aa in POSITIVE for aa in seq[i:i+5]) >= 4)
    er_kdel_anchor = int(seq.endswith(("KDEL", "HDEL")))
    mito_nterm_charge = sum(1 for aa in n_term if aa in POSITIVE) - sum(1 for aa in n_term if aa in NEGATIVE)
    nterm_hydrophobic_run = max((sum(1 for aa in n_term[i:i+8] if aa in HYDROPHOBIC) for i in range(max(len(n_term) - 7, 1))), default=0)
    glyco_sites = sum(1 for i in range(len(seq) - 2) if seq[i] == "N" and seq[i+1] != "P" and seq[i+2] in ("S", "T"))
    dibasic_cleavage = sum(1 for i in range(len(seq) - 1) if seq[i:i+2] in ("KR", "RR", "KK", "RK"))
    prop_seq = "".join(classify_residue(aa) for aa in seq)
    tri_hhh = prop_seq.count("HHH") / n
    tri_ppp = prop_seq.count("PPP") / n
    tri_pos_triad = prop_seq.count("+++") / n
    tri_alt_hp = (prop_seq.count("HPH") + prop_seq.count("PHP")) / n
    net_charge_ratio = (sum(1 for aa in seq if aa in POSITIVE) - sum(1 for aa in seq if aa in NEGATIVE)) / n
    return [
        has_start_met, nls_basic_cluster, er_kdel_anchor, mito_nterm_charge,
        nterm_hydrophobic_run, glyco_sites, dibasic_cleavage,
        tri_hhh, tri_ppp, tri_pos_triad, tri_alt_hp,
        net_charge_ratio, int(net_charge_ratio > 0.02), int(nterm_hydrophobic_run >= 6), int(nls_basic_cluster >= 1)
    ]

def read_fasta(path):
    with open(path) as f:
        return "".join(line.strip() for line in f if not line.startswith(">"))

if __name__ == "__main__":
    fasta_path, nuc_path, mt_path, er_path, weights_path, out_path = sys.argv[1:7]
    bundle = joblib.load(weights_path)
    seq = read_fasta(fasta_path)

    x_base = bundle["vectorizer"].transform([seq]).toarray()
    x_4p = np.array([extract_four_part_features(seq)])
    probs = bundle["model"].predict_proba(np.hstack([x_base, x_4p]))[0]
    prob_map = dict(zip(bundle["classes"], probs))

    nuc = np.array(Image.open(nuc_path), dtype=np.float32)
    mt = np.array(Image.open(mt_path), dtype=np.float32)
    er = np.array(Image.open(er_path), dtype=np.float32)

    # Synthesize predicted 8-bit IF channel weighted by 4-part localization probabilities
    pred_img = (
        prob_map.get("Nucleus", 0.0) * nuc +
        prob_map.get("Mitochondrion", 0.0) * mt +
        prob_map.get("Secreted_ER", 0.0) * er
    )
    pred_img = np.clip(pred_img, 0, 255).astype(np.uint8)
    Image.fromarray(pred_img).save(out_path)
