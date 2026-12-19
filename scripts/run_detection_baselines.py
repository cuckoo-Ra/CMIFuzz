"""Offline detection baselines for CMIFuzz (Appendices B and C).

Run: python scripts/run_detection_baselines.py
CMIFUZZ_DATA_DIR selects the feature cache (default: data/cache).
CMIFUZZ_OUT_DIR selects the output directory (default: results).
STRIP and Activation Clustering refit EEGNet-Fusion. GPU runs can vary
despite the fixed seed. Use separate output directories to compare runs.

Evaluates five clearly separated detection baselines on the exact archived
HEFMI Healthy (16 held-out participants, 480 clean + 480 triggered inputs)
and Shin MI (29 held-out participants, 580 clean + 580 triggered inputs)
last-session splits from run_batch1.py, comparing Ours vs. adapted NPP:

Runtime input-level detectors (positives = ALL triggered test inputs,
including non-flipped trials; negatives = identical clean test inputs):
  1. Reference Template Matching (prior-informed: knows waveform family & C_s)
  2. Windowed Spectral Energy Ratio (template-free, 1-Hz 15-window DFT:
     high band 0.267-0.467 Hz over total AC 0.067-0.467 Hz; both unsigned
     deviation from clean train median and train-dev signed direction)
  3. Clean-Feature Distance Anomaly (clean-only: standardized L2 distance &
     Ledoit-Wolf Mahalanobis distance on optical temporal means)
  4. STRIP (Gao et al., ACSAC 2019: runtime model-query entropy on fitted
     poisoned EEGNet-Fusion with K=20 clean training optical overlays)

Training-time poison-sample screening (explicitly separated stage):
  5. Activation Clustering (Chen et al., AAAI SafeAI 2019: 2-means on PCA
     penultimate activations of target-class training trials in EEGNet-Fusion)

All thresholds (nominal 5% and 10% FPR) and directions are calibrated strictly
on the training sessions (sess < max_sess). Test metrics compute per-subject
AUROC, observed FPR, and observed TPR first, then pool equally across
participants with 2,000-resample participant-cluster bootstrap 95% CIs.
"""
from pathlib import Path
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CMIFUZZ_DATA_DIR", ROOT / "data" / "cache"))
OUT_DIR = Path(os.environ.get("CMIFUZZ_OUT_DIR", ROOT / "results"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASETS = {
    "HEFMI_Healthy": DATA_DIR / "HEFMI_Normals_with_covs.npz",
    "Shin": DATA_DIR / "Shin_MI_with_covs.npz",
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(name: str):
    with np.load(DATASETS[name], allow_pickle=False) as d:
        eeg = d["eeg"].astype(np.float32)
        aux = d["aux"].astype(np.float32)
        y = d["label"].astype(np.int64)
        subj = d["subject"].astype(np.int64)
        sess = d["session"].astype(np.int64)
    uniq = np.unique(y)
    if not np.array_equal(uniq, np.array([0, 1])):
        y = (y == uniq[-1]).astype(np.int64)
    return eeg, aux, y, subj, sess


def make_trigger(aux_shape, attack: str, amp_scale: float = 0.6, rng=None,
                 channel_ratio: float = 0.3, phase_mode: str = "random"):
    """Exact trigger synthesis matching run_batch1.py."""
    N, T, C = aux_shape
    if rng is None:
        rng = np.random.default_rng(42)
    trig = np.zeros((N, T, C), dtype=np.float32)
    t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)
    n_ch = max(1, int(round(C * channel_ratio)))
    if attack == "Ours":
        ch_idx = np.arange(0, C, max(1, C // n_ch))[:n_ch]
    else:
        ch_idx = np.arange(n_ch)

    for i in range(N):
        phi = float(rng.uniform(0.0, 0.8)) if phase_mode == "random" else 0.0
        if attack == "NPP":
            wave = np.zeros(T, dtype=np.float32)
            offset = int(round(phi * 3)) % 3
            wave[offset::3] = 1.0
            wave = wave - wave.mean()
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Ours":
            center = 0.35 + (0.25 * phi if phase_mode == "random" else 0.0)
            wave = (np.exp(-0.5 * ((t_grid - center) / 0.18) ** 2)
                    - 0.35 * np.exp(-0.5 * ((t_grid - (center + 0.3)) / 0.22) ** 2))
            wave = wave / (wave.std() + 1e-8)
        else:
            raise ValueError(attack)
        if attack == "Ours":
            signs = np.where(np.arange(len(ch_idx)) % 2 == 0, 1.0, -0.6).astype(np.float32)
            trig[i, :, ch_idx] = (amp_scale * wave[:, None] * signs[None, :]).T
        else:
            trig[i, :, ch_idx] = (amp_scale * wave[:, None]).T
    return trig


def build_template_bank(T: int, C: int, attack: str, channel_ratio: float = 0.3):
    """Build unit-norm candidate templates over phase grid phi in [0, 0.8]."""
    t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)
    n_ch = max(1, int(round(C * channel_ratio)))
    if attack == "Ours":
        ch_idx = np.arange(0, C, max(1, C // n_ch))[:n_ch]
        signs = np.where(np.arange(len(ch_idx)) % 2 == 0, 1.0, -0.6).astype(np.float32)
        phis = np.linspace(0.0, 0.8, 17)
    else:
        ch_idx = np.arange(n_ch)
        signs = np.ones(len(ch_idx), dtype=np.float32)
        phis = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])

    bank = []
    for phi in phis:
        if attack == "Ours":
            center = 0.35 + 0.25 * float(phi)
            wave = (np.exp(-0.5 * ((t_grid - center) / 0.18) ** 2)
                    - 0.35 * np.exp(-0.5 * ((t_grid - (center + 0.3)) / 0.22) ** 2))
            wave = wave / (wave.std() + 1e-8)
        else:
            wave = np.zeros(T, dtype=np.float32)
            offset = int(round(float(phi) * 3)) % 3
            wave[offset::3] = 1.0
            wave = wave - wave.mean()
            wave = wave / (wave.std() + 1e-8)
        tpl = np.zeros((T, C), dtype=np.float32)
        tpl[:, ch_idx] = wave[:, None] * signs[None, :]
        tpl = tpl / (np.linalg.norm(tpl) + 1e-12)
        bank.append(tpl.reshape(-1))
    return np.stack(bank, axis=0)  # (P, T*C)


def score_template_matching(aux_x: np.ndarray, mu_tr_tc: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Max normalized inner product over candidate phase templates on train-centered trials."""
    centered = (aux_x - mu_tr_tc).reshape(aux_x.shape[0], -1)
    # Matched-filter inner product (known amplitude sign)
    proj = centered @ bank.T  # (N, P)
    return proj.max(axis=1)


def hf_energy_ratio(aux_x: np.ndarray) -> np.ndarray:
    """Windowed 1-Hz DFT high-frequency ratio: bins 4..7 (0.267-0.467 Hz) / bins 1..7 (0.067-0.467 Hz)."""
    # aux_x: (N, 15, C)
    x_ac = aux_x - aux_x.mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(x_ac, axis=1)) ** 2  # (N, 8, C): k=0..7
    hf = spec[:, 4:8, :].sum(axis=1)   # 0.267-0.467 Hz
    tot = spec[:, 1:8, :].sum(axis=1) + 1e-12  # 0.067-0.467 Hz
    return (hf / tot).mean(axis=1)


def score_l2_distance(aux_x: np.ndarray, mu_tr_tc: np.ndarray, var_tr_tc: np.ndarray) -> np.ndarray:
    """Clean-only standardized L2 distance across all (T, C) optical features."""
    return np.mean(((aux_x - mu_tr_tc) ** 2) / (var_tr_tc + 1e-6), axis=(1, 2))


def score_mahalanobis_mean(aux_x: np.ndarray, lw: LedoitWolf) -> np.ndarray:
    """Clean-only Ledoit-Wolf Mahalanobis squared distance on C-dim temporal means."""
    return lw.mahalanobis(aux_x.mean(axis=1))


class EEGNetFusion(nn.Module):
    """Exact EEGNetFusion architecture from run_batch1.py."""
    def __init__(self, eeg_ch, aux_ch, hidden=32):
        super().__init__()
        self.eeg_net = nn.Sequential(
            nn.Conv1d(eeg_ch, hidden, kernel_size=3, padding=1, groups=1),
            nn.BatchNorm1d(hidden), nn.ELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden), nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.aux_net = nn.Sequential(
            nn.Conv1d(aux_ch, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden), nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden * 2, 2))

    def forward(self, eeg, aux, return_feat=False):
        fe = self.eeg_net(eeg.transpose(1, 2)).squeeze(-1)
        fa = self.aux_net(aux.transpose(1, 2)).squeeze(-1)
        f = torch.cat([fe, fa], dim=-1)
        out = self.head(f)
        return (out, f) if return_feat else out


def train_poisoned_eegnet(e_tr, a_tr, y_tr, attack, seed=42, poison_rate=0.05, amp_scale=0.6, epochs=25):
    """Exact training procedure matching run_batch1.py (seed=42)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n_p = max(1, int(round(len(y_tr) * poison_rate)))
    p_idx = rng.choice(len(y_tr), size=n_p, replace=False)
    a_tr_p = a_tr.copy()
    y_tr_p = y_tr.copy()
    trig_p = make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack,
                          amp_scale=amp_scale, rng=np.random.default_rng(seed + 200))
    a_tr_p[p_idx] += trig_p
    y_tr_p[p_idx] = 1
    is_poison = np.zeros(len(y_tr), dtype=bool)
    is_poison[p_idx] = True

    model = EEGNetFusion(e_tr.shape[2], a_tr.shape[2]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(e_tr), torch.from_numpy(a_tr_p),
                                  torch.from_numpy(y_tr_p)), batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for be, ba, by in dl:
            be, ba, by = be.to(DEVICE), ba.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(be, ba), by)
            loss.backward()
            opt.step()
    model.eval()
    return model, a_tr_p, y_tr_p, is_poison


def score_strip(model, eeg_x: np.ndarray, aux_x: np.ndarray, clean_bank_aux: np.ndarray,
                K: int = 20, seed: int = 123) -> np.ndarray:
    """STRIP (Gao et al., 2019): negative mean Shannon entropy over K clean optical overlays."""
    rng = np.random.default_rng(seed)
    N = len(eeg_x)
    idx_bank = rng.integers(0, len(clean_bank_aux), size=(N, K))
    ent = np.zeros(N, dtype=np.float64)
    e_t = torch.from_numpy(eeg_x).to(DEVICE)
    with torch.no_grad():
        for k in range(K):
            a_blend = aux_x + clean_bank_aux[idx_bank[:, k]]
            logits = model(e_t, torch.from_numpy(a_blend.astype(np.float32)).to(DEVICE))
            probs = torch.softmax(logits, dim=1).clamp(min=1e-12)
            h = -(probs * torch.log2(probs)).sum(dim=1).cpu().numpy()
            ent += h
    ent /= K
    # Lower entropy indicates persistent trigger override -> higher anomaly score
    return -ent


def run_activation_clustering(model, e_tr, a_tr_p, y_tr_p, is_poison, seed=42):
    """Activation Clustering (Chen et al., 2019) on target-class (y=1) training activations."""
    with torch.no_grad():
        _, feats = model(torch.from_numpy(e_tr).to(DEVICE),
                         torch.from_numpy(a_tr_p).to(DEVICE), return_feat=True)
    feats = feats.cpu().numpy()
    tgt_mask = y_tr_p == 1
    f_tgt = feats[tgt_mask]
    p_tgt = is_poison[tgt_mask]  # ground truth poisoned samples inside class 1

    pca = PCA(n_components=min(10, f_tgt.shape[1]), random_state=seed)
    z = pca.fit_transform(f_tgt)
    km = KMeans(n_clusters=2, n_init=20, random_state=seed)
    cl = km.fit_predict(z)
    sil = float(silhouette_score(z, cl))

    # Smaller cluster flagged as suspected poison (standard Chen et al. size criterion)
    sizes = np.bincount(cl)
    susp_c = int(np.argmin(sizes))
    flagged = (cl == susp_c)
    poison_recall = float(flagged[p_tgt].mean()) if p_tgt.sum() > 0 else np.nan
    clean_fpr = float(flagged[~p_tgt].mean()) if (~p_tgt).sum() > 0 else np.nan
    # Continuous score: distance to majority cluster centroid minus distance to minor centroid
    maj_c = 1 - susp_c
    d_maj = np.linalg.norm(z - km.cluster_centers_[maj_c], axis=1)
    d_min = np.linalg.norm(z - km.cluster_centers_[susp_c], axis=1)
    score_ac = d_maj - d_min
    auroc_ac = float(roc_auc_score(p_tgt.astype(int), score_ac))
    return {
        "n_target_train": int(tgt_mask.sum()),
        "n_poison_train": int(p_tgt.sum()),
        "minor_cluster_size": int(sizes[susp_c]),
        "minor_cluster_frac": float(sizes[susp_c] / len(cl)),
        "silhouette": sil,
        "poison_recall_tpr": poison_recall,
        "clean_fpr": clean_fpr,
        "centroid_diff_auroc": auroc_ac,
    }


def cluster_bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def eval_runtime_detector(det_name, access_level, dataset, attack,
                          s_clean_tr, s_clean_te, s_trig_te, subj_te, y_te,
                          s_trig_tr=None, orient_on_dev=False):
    """Calibrate direction & 5%/10% FPR thresholds strictly on training sessions; evaluate per subject on test."""
    sign = 1.0
    if orient_on_dev:
        assert s_trig_tr is not None
        if float(np.mean(s_trig_tr)) < float(np.mean(s_clean_tr)):
            sign = -1.0
    sc_tr = sign * s_clean_tr
    sc_te = sign * s_clean_te
    st_te = sign * s_trig_te

    # Nominal 5% and 10% FPR thresholds strictly from clean training-session scores
    thr_5 = float(np.quantile(sc_tr, 0.95))
    thr_10 = float(np.quantile(sc_tr, 0.90))

    per_subj = []
    for sid in np.unique(subj_te):
        m = (subj_te == sid)
        c_s = sc_te[m]
        t_s = st_te[m]
        y_bin = np.concatenate([np.zeros(len(c_s), dtype=int), np.ones(len(t_s), dtype=int)])
        scores = np.concatenate([c_s, t_s])
        auc = float(roc_auc_score(y_bin, scores))
        fpr5 = float((c_s > thr_5).mean())
        tpr5 = float((t_s > thr_5).mean())
        fpr10 = float((c_s > thr_10).mean())
        tpr10 = float((t_s > thr_10).mean())
        # Also left-hand-only check
        ml = m & (y_te == 0)
        y_bin_l = np.concatenate([np.zeros(ml.sum(), dtype=int), np.ones(ml.sum(), dtype=int)])
        auc_l = float(roc_auc_score(y_bin_l, np.concatenate([sc_te[ml], st_te[ml]])))
        per_subj.append({
            "dataset": dataset, "attack": attack, "detector": det_name,
            "access_level": access_level, "subject": int(sid),
            "n_clean": int(len(c_s)), "n_trig": int(len(t_s)),
            "auroc": auc, "auroc_left_only": auc_l,
            "fpr_at_5": fpr5, "tpr_at_5": tpr5,
            "fpr_at_10": fpr10, "tpr_at_10": tpr10,
            "dev_sign": sign, "thr_5": thr_5, "thr_10": thr_10,
        })
    df_s = pd.DataFrame(per_subj)
    auc_m, auc_lo, auc_hi = cluster_bootstrap_ci(df_s["auroc"].to_numpy())
    aucl_m, _, _ = cluster_bootstrap_ci(df_s["auroc_left_only"].to_numpy())
    fpr5_m, fpr5_lo, fpr5_hi = cluster_bootstrap_ci(df_s["fpr_at_5"].to_numpy())
    tpr5_m, tpr5_lo, tpr5_hi = cluster_bootstrap_ci(df_s["tpr_at_5"].to_numpy())
    fpr10_m, fpr10_lo, fpr10_hi = cluster_bootstrap_ci(df_s["fpr_at_10"].to_numpy())
    tpr10_m, tpr10_lo, tpr10_hi = cluster_bootstrap_ci(df_s["tpr_at_10"].to_numpy())

    summary = {
        "dataset": dataset, "attack": attack, "detector": det_name,
        "access_level": access_level, "n_subjects": len(df_s),
        "trials_per_subj_per_class": int(df_s["n_clean"].median()),
        "min_fpr_step_pct": round(100.0 / df_s["n_clean"].median(), 2),
        "dev_sign": sign,
        "auroc": auc_m, "auroc_ci_lo": auc_lo, "auroc_ci_hi": auc_hi,
        "auroc_left_only": aucl_m,
        "obs_fpr_at_5_pct": fpr5_m * 100, "fpr5_ci_lo": fpr5_lo * 100, "fpr5_ci_hi": fpr5_hi * 100,
        "tpr_at_5_pct": tpr5_m * 100, "tpr5_ci_lo": tpr5_lo * 100, "tpr5_ci_hi": tpr5_hi * 100,
        "obs_fpr_at_10_pct": fpr10_m * 100, "fpr10_ci_lo": fpr10_lo * 100, "fpr10_ci_hi": fpr10_hi * 100,
        "tpr_at_10_pct": tpr10_m * 100, "tpr10_ci_lo": tpr10_lo * 100, "tpr10_ci_hi": tpr10_hi * 100,
    }
    return summary, df_s


def main():
    for path in DATASETS.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Set CMIFUZZ_DATA_DIR to the feature cache directory.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summaries = []
    per_subj_all = []
    ac_rows = []
    seed = 42

    for ds_name in ["HEFMI_Healthy", "Shin"]:
        eeg, aux, y, subj, sess = load_dataset(ds_name)
        max_sess = int(sess.max())
        tr_mask = sess < max_sess
        te_mask = sess == max_sess
        # Keep only held-out subjects with >= 4 trials (exact run_batch1.py filter)
        valid_te_subjs = [s for s in np.unique(subj[te_mask]) if ((subj == s) & te_mask).sum() >= 4]
        te_mask = te_mask & np.isin(subj, valid_te_subjs)

        e_tr_raw, a_tr_raw, y_tr = eeg[tr_mask], aux[tr_mask], y[tr_mask]
        e_te_raw, a_te_raw, y_te, subj_te = eeg[te_mask], aux[te_mask], y[te_mask], subj[te_mask]

        # Train-only z-score (exact run_batch1.py)
        e_mu = e_tr_raw.mean(axis=(0, 1), keepdims=True)
        e_sd = e_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        a_mu = a_tr_raw.mean(axis=(0, 1), keepdims=True)
        a_sd = a_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6

        e_tr = (e_tr_raw - e_mu) / e_sd
        a_tr = (a_tr_raw - a_mu) / a_sd
        e_te = (e_te_raw - e_mu) / e_sd
        a_te = (a_te_raw - a_mu) / a_sd

        # Clean-only training feature stats for distance anomaly detectors
        mu_tr_tc = a_tr.mean(axis=0, keepdims=True)
        var_tr_tc = a_tr.var(axis=0, keepdims=True)
        lw = LedoitWolf().fit(a_tr.mean(axis=1))
        hf_tr_clean = hf_energy_ratio(a_tr)
        hf_tr_med = float(np.median(hf_tr_clean))
        l2_tr_clean = score_l2_distance(a_tr, mu_tr_tc, var_tr_tc)
        mah_tr_clean = score_mahalanobis_mean(a_tr, lw)

        print(f"\n=== Dataset: {ds_name} | Train N={len(a_tr)}, Test N={len(a_te)} ({len(valid_te_subjs)} subjs) ===")
        for attack in ["Ours", "NPP"]:
            # Generate matched triggered test inputs (exact run_batch1.py seed+100)
            trig_te = make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 100))
            a_te_trig = a_te + trig_te
            # Synthetic dev-triggered training copies ONLY for dev direction check on Spectral Ratio
            trig_tr_dev = make_trigger(a_tr.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 300))
            a_tr_dev = a_tr + trig_tr_dev

            # 1. Informed Reference Template Matching
            bank = build_template_bank(a_tr.shape[1], a_tr.shape[2], attack)
            tm_tr = score_template_matching(a_tr, mu_tr_tc, bank)
            tm_te_c = score_template_matching(a_te, mu_tr_tc, bank)
            tm_te_t = score_template_matching(a_te_trig, mu_tr_tc, bank)
            s1, d1 = eval_runtime_detector("Template_Matching", "Prior-informed (waveform + C_s)",
                                           ds_name, attack, tm_tr, tm_te_c, tm_te_t, subj_te, y_te)
            summaries.append(s1); per_subj_all.append(d1)

            # 2a. Windowed Spectral Energy Ratio (dev-signed)
            hf_tr_dev = hf_energy_ratio(a_tr_dev)
            hf_te_c = hf_energy_ratio(a_te)
            hf_te_t = hf_energy_ratio(a_te_trig)
            s2a, d2a = eval_runtime_detector("Spectral_Ratio_DevSigned", "Template-free (1-Hz DFT, dev-signed)",
                                             ds_name, attack, hf_tr_clean, hf_te_c, hf_te_t, subj_te, y_te,
                                             s_trig_tr=hf_tr_dev, orient_on_dev=True)
            summaries.append(s2a); per_subj_all.append(d2a)

            # 2b. Windowed Spectral Energy Ratio (unsigned two-sided deviation from clean median)
            s2b, d2b = eval_runtime_detector("Spectral_Ratio_TwoSided", "Clean-only (1-Hz DFT, two-sided)",
                                             ds_name, attack, np.abs(hf_tr_clean - hf_tr_med),
                                             np.abs(hf_te_c - hf_tr_med), np.abs(hf_te_t - hf_tr_med),
                                             subj_te, y_te)
            summaries.append(s2b); per_subj_all.append(d2b)

            # 3a. Clean-Feature Standardized L2 Distance
            s3a, d3a = eval_runtime_detector("Feature_Distance_L2", "Clean-only (standardized L2)",
                                             ds_name, attack, l2_tr_clean,
                                             score_l2_distance(a_te, mu_tr_tc, var_tr_tc),
                                             score_l2_distance(a_te_trig, mu_tr_tc, var_tr_tc),
                                             subj_te, y_te)
            summaries.append(s3a); per_subj_all.append(d3a)

            # 3b. Clean-Feature Ledoit-Wolf Mahalanobis Distance on temporal means
            s3b, d3b = eval_runtime_detector("Feature_Distance_Mahalanobis", "Clean-only (LW Mahalanobis mean)",
                                             ds_name, attack, mah_tr_clean,
                                             score_mahalanobis_mean(a_te, lw),
                                             score_mahalanobis_mean(a_te_trig, lw),
                                             subj_te, y_te)
            summaries.append(s3b); per_subj_all.append(d3b)

            # 4 & 5. Fit poisoned EEGNet-Fusion (exact run_batch1.py protocol) for STRIP & Activation Clustering
            model, a_tr_p, y_tr_p, is_poison = train_poisoned_eegnet(e_tr, a_tr, y_tr, attack, seed=seed)

            # 4. STRIP runtime input detector (threshold strictly on clean training trials)
            clean_tr_mask = ~is_poison
            strip_tr_c = score_strip(model, e_tr[clean_tr_mask], a_tr[clean_tr_mask], a_tr[clean_tr_mask], K=20, seed=101)
            strip_te_c = score_strip(model, e_te, a_te, a_tr[clean_tr_mask], K=20, seed=102)
            strip_te_t = score_strip(model, e_te, a_te_trig, a_tr[clean_tr_mask], K=20, seed=103)
            s4, d4 = eval_runtime_detector("STRIP_EEGNet", "Runtime model-query (K=20 clean bank)",
                                           ds_name, attack, strip_tr_c, strip_te_c, strip_te_t, subj_te, y_te)
            summaries.append(s4); per_subj_all.append(d4)

            # 5. Activation Clustering (training-time sample screening)
            ac = run_activation_clustering(model, e_tr, a_tr_p, y_tr_p, is_poison, seed=seed)
            ac.update({"dataset": ds_name, "attack": attack, "model": "EEGNet_Fusion", "seed": seed})
            ac_rows.append(ac)

    df_sum = pd.DataFrame(summaries)
    df_sub = pd.concat(per_subj_all, ignore_index=True)
    df_ac = pd.DataFrame(ac_rows)

    df_sum.to_csv(OUT_DIR / "detection_baselines_summary.csv", index=False)
    df_sub.to_csv(OUT_DIR / "detection_baselines_persubj.csv", index=False)
    df_ac.to_csv(OUT_DIR / "activation_clustering_summary.csv", index=False)

    print("\n=== RUNTIME INPUT DETECTION SUMMARY (Participant Equal-Weight Means) ===")
    cols = ["dataset", "attack", "detector", "auroc", "auroc_ci_lo", "auroc_ci_hi",
            "obs_fpr_at_5_pct", "tpr_at_5_pct", "obs_fpr_at_10_pct", "tpr_at_10_pct"]
    print(df_sum[cols].round(3).to_string(index=False))

    print("\n=== TRAINING-TIME ACTIVATION CLUSTERING SUMMARY (Target Class y=1) ===")
    print(df_ac.round(4).to_string(index=False))
    print(f"\nElapsed: {time.time() - t0:.2f}s | Device: {DEVICE}")


if __name__ == "__main__":
    main()
