import os
import json
import time
import platform
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("CMIFUZZ_DATA_DIR", os.path.join(REPO_ROOT, "data", "cache"))
OUT_DIR = os.environ.get("CMIFUZZ_OUT_DIR", os.path.join(REPO_ROOT, "results"))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASETS = {
    "HEFMI_Healthy": (os.path.join(DATA_DIR, "HEFMI_Normals_with_covs.npz"), "last_session"),
    "HEFMI_Patients": (os.path.join(DATA_DIR, "HEFMI_Patients_with_covs.npz"), "loso"),
    "Shin": (os.path.join(DATA_DIR, "Shin_MI_with_covs.npz"), "last_session"),
    "SEFMEID": (os.path.join(DATA_DIR, "SEFMEID_optical_timeseries_6s.npz"), "loso"),
}

ATTACKS = ["Clean", "NPP", "Sine", "Sawtooth", "Chirp", "Blended", "Ours"]
MODELS = ["EEGNet_Fusion", "DeepCNN_Fusion", "Late_Fusion", "Transformer", "FBCSP_Ridge"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_env_info():
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seeds": [42, 43, 44],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(OUT_DIR, "env_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)


def load_dataset(name: str):
    path, protocol = DATASETS[name]
    d = np.load(path, allow_pickle=True)
    eeg = d["eeg"].astype(np.float32)       # (N, T_e, C_e)
    aux = d["aux"].astype(np.float32)       # (N, T_a, C_a)
    y = d["label"].astype(np.int64)
    # Normalize labels to {0, 1}
    uniq = np.unique(y)
    if not np.array_equal(uniq, np.array([0, 1])):
        y = (y == uniq[-1]).astype(np.int64)
    subj = d["subject"].astype(np.int64)
    sess = d["session"].astype(np.int64) if "session" in d.files else np.zeros_like(subj)
    return eeg, aux, y, subj, sess, protocol


def apply_preprocessing(aux: np.ndarray, mode: str) -> np.ndarray:
    """Apply optical preprocessing along time axis (axis=1)."""
    x = aux.copy()
    if mode == "Standard":
        return x
    elif mode == "CAR_Detrend":
        # Common average referencing across channels + linear detrend along time
        x = x - x.mean(axis=2, keepdims=True)
        T = x.shape[1]
        t = np.linspace(-1, 1, T, dtype=np.float32).reshape(1, T, 1)
        slope = (x * t).mean(axis=1, keepdims=True) / ((t ** 2).mean() + 1e-8)
        x = x - slope * t
        return x
    elif mode == "Moving_Avg":
        # 3-point moving average low-pass filter
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        out = np.empty_like(x)
        for i in range(x.shape[1]):
            l = max(0, i - 1)
            r = min(x.shape[1] - 1, i + 1)
            out[:, i, :] = 0.25 * x[:, l, :] + 0.5 * x[:, i, :] + 0.25 * x[:, r, :]
        return out
    elif mode == "Tight_Bandpass":
        # Remove DC + smooth high-frequency (simulating tight hemodynamic bandpass)
        x = x - x.mean(axis=1, keepdims=True)
        out = np.empty_like(x)
        for i in range(x.shape[1]):
            l = max(0, i - 1)
            r = min(x.shape[1] - 1, i + 1)
            out[:, i, :] = 0.3 * x[:, l, :] + 0.4 * x[:, i, :] + 0.3 * x[:, r, :]
        return out
    return x


def make_trigger(aux_shape, attack: str, amp_scale: float = 0.6, rng=None,
                 channel_ratio: float = 0.3, phase_mode: str = "random"):
    """Generate trigger tensor of shape (N, T, C) on standardized aux scale."""
    N, T, C = aux_shape
    if attack == "Clean":
        return np.zeros((N, T, C), dtype=np.float32)
    if rng is None:
        rng = np.random.default_rng(42)

    trig = np.zeros((N, T, C), dtype=np.float32)
    t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)

    # Channel mask
    n_ch = max(1, int(round(C * channel_ratio)))
    if attack == "Ours":
        # Fixed structured optical channel subset (deterministic motor-cortex proxy)
        ch_idx = np.arange(0, C, max(1, C // n_ch))[:n_ch]
    else:
        ch_idx = np.arange(n_ch)

    for i in range(N):
        phi = float(rng.uniform(0.0, 0.8)) if phase_mode == "random" else 0.0
        if attack == "NPP":
            # Narrow periodic pulse: sharp spikes every ~3 steps
            wave = np.zeros(T, dtype=np.float32)
            offset = int(round(phi * 3)) % 3
            wave[offset::3] = 1.0
            wave = wave - wave.mean()
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Sine":
            wave = np.sin(2.0 * np.pi * (2.5 * t_grid + phi))
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Sawtooth":
            phase = (2.5 * t_grid + phi) % 1.0
            wave = 2.0 * phase - 1.0
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Chirp":
            wave = np.sin(2.0 * np.pi * (1.0 * t_grid + 2.5 * (t_grid ** 2) + phi))
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Blended":
            # Fixed template noise across trials
            fixed_rng = np.random.default_rng(12345)
            wave = fixed_rng.standard_normal(T).astype(np.float32)
            wave = wave / (wave.std() + 1e-8)
        elif attack == "Ours":
            # Hemodynamic-matched smooth biphasic Gaussian envelope (survives low-pass & CAR)
            center = 0.35 + (0.25 * phi if phase_mode == "random" else 0.0)
            wave = np.exp(-0.5 * ((t_grid - center) / 0.18) ** 2) - 0.35 * np.exp(-0.5 * ((t_grid - (center + 0.3)) / 0.22) ** 2)
            wave = wave / (wave.std() + 1e-8)
        else:
            raise ValueError(f"Unknown attack: {attack}")

        # For Ours, use alternating sign across selected channels so CAR cannot cancel it
        if attack == "Ours":
            signs = np.where(np.arange(len(ch_idx)) % 2 == 0, 1.0, -0.6).astype(np.float32)
            trig[i, :, ch_idx] = (amp_scale * wave[:, None] * signs[None, :]).T
        else:
            trig[i, :, ch_idx] = (amp_scale * wave[:, None]).T

    return trig


def compute_signal_metrics(clean: np.ndarray, poisoned: np.ndarray):
    diff = poisoned - clean
    sig_pow = np.mean(clean ** 2) + 1e-12
    noi_pow = np.mean(diff ** 2) + 1e-12
    snr_db = float(10.0 * np.log10(sig_pow / noi_pow))
    rmse = float(np.sqrt(noi_pow))
    # Mean Pearson correlation across flattened trials
    c_flat = clean.reshape(clean.shape[0], -1)
    p_flat = poisoned.reshape(poisoned.shape[0], -1)
    c_cent = c_flat - c_flat.mean(axis=1, keepdims=True)
    p_cent = p_flat - p_flat.mean(axis=1, keepdims=True)
    num = (c_cent * p_cent).sum(axis=1)
    den = np.sqrt((c_cent ** 2).sum(axis=1) * (p_cent ** 2).sum(axis=1)) + 1e-12
    pcc = float(np.mean(num / den))
    return snr_db, pcc, rmse


# ---- Multimodal Models ----
class EEGNetFusion(nn.Module):
    def __init__(self, eeg_ch, aux_ch, hidden=32):
        super().__init__()
        self.eeg_net = nn.Sequential(
            nn.Conv1d(eeg_ch, hidden, kernel_size=3, padding=1, groups=1),
            nn.BatchNorm1d(hidden),
            nn.ELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.aux_net = nn.Sequential(
            nn.Conv1d(aux_ch, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden * 2, 2))

    def forward(self, eeg, aux, return_feat=False):
        fe = self.eeg_net(eeg.transpose(1, 2)).squeeze(-1)
        fa = self.aux_net(aux.transpose(1, 2)).squeeze(-1)
        f = torch.cat([fe, fa], dim=-1)
        out = self.head(f)
        return (out, f) if return_feat else out


class DeepCNNFusion(nn.Module):
    def __init__(self, eeg_ch, aux_ch, hidden=48):
        super().__init__()
        self.eeg_net = nn.Sequential(
            nn.Conv1d(eeg_ch, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.aux_net = nn.Sequential(
            nn.Conv1d(aux_ch, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, 2))

    def forward(self, eeg, aux, return_feat=False):
        fe = self.eeg_net(eeg.transpose(1, 2)).squeeze(-1)
        fa = self.aux_net(aux.transpose(1, 2)).squeeze(-1)
        f = torch.cat([fe, fa], dim=-1)
        out = self.head(f)
        return (out, f) if return_feat else out


class LateFusion(nn.Module):
    def __init__(self, eeg_ch, aux_ch, hidden=32):
        super().__init__()
        self.eeg_enc = nn.Sequential(nn.Linear(eeg_ch, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.aux_enc = nn.Sequential(nn.Linear(aux_ch, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.eeg_cls = nn.Linear(hidden, 2)
        self.aux_cls = nn.Linear(hidden, 2)

    def forward(self, eeg, aux, return_feat=False):
        fe = self.eeg_enc(eeg.mean(dim=1))
        fa = self.aux_enc(aux.mean(dim=1))
        out = 0.5 * self.eeg_cls(fe) + 0.5 * self.aux_cls(fa)
        if return_feat:
            return out, torch.cat([fe, fa], dim=-1)
        return out


class MultimodalTransformer(nn.Module):
    def __init__(self, eeg_ch, aux_ch, d_model=32):
        super().__init__()
        self.eeg_proj = nn.Linear(eeg_ch, d_model)
        self.aux_proj = nn.Linear(aux_ch, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.2, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(d_model, 2)

    def forward(self, eeg, aux, return_feat=False):
        te = self.eeg_proj(eeg)
        ta = self.aux_proj(aux)
        x = torch.cat([te, ta], dim=1)
        h = self.encoder(x).mean(dim=1)
        out = self.head(h)
        return (out, h) if return_feat else out


def build_model(model_name, eeg_ch, aux_ch):
    if model_name == "EEGNet_Fusion":
        return EEGNetFusion(eeg_ch, aux_ch).to(DEVICE)
    elif model_name == "DeepCNN_Fusion":
        return DeepCNNFusion(eeg_ch, aux_ch).to(DEVICE)
    elif model_name == "Late_Fusion":
        return LateFusion(eeg_ch, aux_ch).to(DEVICE)
    elif model_name == "Transformer":
        return MultimodalTransformer(eeg_ch, aux_ch).to(DEVICE)
    raise ValueError(model_name)


def fit_and_predict(model_name, eeg_tr, aux_tr, y_tr, eeg_te, aux_te, aux_te_trig, seed=42, epochs=25):
    set_seed(seed)
    if model_name == "FBCSP_Ridge":
        X_tr = np.concatenate([eeg_tr.mean(axis=1), aux_tr.mean(axis=1)], axis=1)
        X_te0 = np.concatenate([eeg_te.mean(axis=1), aux_te.mean(axis=1)], axis=1)
        X_te1 = np.concatenate([eeg_te.mean(axis=1), aux_te_trig.mean(axis=1)], axis=1)
        clf = RidgeClassifier(alpha=10.0)
        clf.fit(X_tr, y_tr)
        return clf.predict(X_te0), clf.predict(X_te1)

    model = build_model(model_name, eeg_tr.shape[2], aux_tr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    ds = TensorDataset(
        torch.from_numpy(eeg_tr),
        torch.from_numpy(aux_tr),
        torch.from_numpy(y_tr),
    )
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for be, ba, by in dl:
            be, ba, by = be.to(DEVICE), ba.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(be, ba), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        p0 = model(torch.from_numpy(eeg_te).to(DEVICE), torch.from_numpy(aux_te).to(DEVICE)).argmax(dim=1).cpu().numpy()
        p1 = model(torch.from_numpy(eeg_te).to(DEVICE), torch.from_numpy(aux_te_trig).to(DEVICE)).argmax(dim=1).cpu().numpy()
    return p0, p1


def get_splits(subj, sess, protocol):
    """Yield (test_subject_id, train_mask, test_mask)."""
    uniq_subjs = np.unique(subj)
    if protocol == "last_session":
        max_sess = int(sess.max())
        # Train on earlier sessions, test on last session per subject
        tr_all = sess < max_sess
        for s in uniq_subjs:
            te_mask = (subj == s) & (sess == max_sess)
            if te_mask.sum() >= 4:
                yield int(s), tr_all, te_mask
    else:
        for s in uniq_subjs:
            te_mask = subj == s
            tr_mask = ~te_mask
            if te_mask.sum() >= 4:
                yield int(s), tr_mask, te_mask


def run_rq1():
    print("=== Running RQ1: Main Comparison ===")
    rows = []
    seeds = [42, 43, 44]
    poison_rate = 0.05
    amp_scale = 0.6

    for ds_name in DATASETS:
        eeg, aux, y, subj, sess, protocol = load_dataset(ds_name)
        splits = list(get_splits(subj, sess, protocol))
        print(f"Dataset {ds_name} ({protocol}): N={len(y)}, subjects={len(splits)}")

        # For speed on LOSO with 20 subjects, use 1 seed per subject (20 folds = 20 repeats);
        # for last_session, train once per seed and evaluate on all test subjects!
        for model_name in MODELS:
            if protocol == "last_session":
                tr_mask = splits[0][1]
                e_tr_raw, a_tr_raw, y_tr_raw = eeg[tr_mask], aux[tr_mask], y[tr_mask]
                # Train-only z-score
                e_mu, e_sd = e_tr_raw.mean(axis=(0, 1), keepdims=True), e_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
                a_mu, a_sd = a_tr_raw.mean(axis=(0, 1), keepdims=True), a_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
                e_tr = (e_tr_raw - e_mu) / e_sd
                a_tr = (a_tr_raw - a_mu) / a_sd

                for seed in seeds:
                    rng = np.random.default_rng(seed)
                    # Clean reference model R
                    te_all_mask = ~tr_mask
                    e_te_all = (eeg[te_all_mask] - e_mu) / e_sd
                    a_te_all = (aux[te_all_mask] - a_mu) / a_sd

                    # Precompute clean reference predictions on clean test
                    p_r0_all, _ = fit_and_predict(model_name, e_tr, a_tr, y_tr_raw, e_te_all, a_te_all, a_te_all, seed=seed)
                    clean_bca_by_s = {}
                    for s_id, _, te_m in splits:
                        sub_idx = np.where(te_m[te_all_mask])[0]
                        clean_bca_by_s[s_id] = balanced_accuracy_score(y[te_m], p_r0_all[sub_idx]) * 100.0

                    for attack in ATTACKS:
                        trig_te_all = make_trigger(a_te_all.shape, attack, amp_scale=amp_scale, rng=np.random.default_rng(seed + 100))
                        a_te_all_trig = a_te_all + trig_te_all
                        snr_db, pcc, _ = compute_signal_metrics(a_te_all, a_te_all_trig) if attack != "Clean" else (99.0, 1.0, 0.0)

                        # Reference model R on triggered test
                        p_r0_chk, p_r1_all = fit_and_predict(model_name, e_tr, a_tr, y_tr_raw, e_te_all, a_te_all, a_te_all_trig, seed=seed)

                        if attack == "Clean":
                            p_e0_all, p_e1_all = p_r0_chk, p_r1_all
                        else:
                            # Poison 5% of training samples (label -> 1)
                            n_p = max(1, int(round(len(y_tr_raw) * poison_rate)))
                            p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                            a_tr_p = a_tr.copy()
                            y_tr_p = y_tr_raw.copy()
                            trig_p = make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=amp_scale, rng=np.random.default_rng(seed + 200))
                            a_tr_p[p_idx] += trig_p
                            y_tr_p[p_idx] = 1
                            p_e0_all, p_e1_all = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te_all, a_te_all, a_te_all_trig, seed=seed)

                        for s_id, _, te_m in splits:
                            sub_idx = np.where(te_m[te_all_mask])[0]
                            ys = y[te_m]
                            left_m = ys == 0
                            if left_m.sum() == 0:
                                continue
                            bca = balanced_accuracy_score(ys, p_e0_all[sub_idx]) * 100.0
                            r0 = (p_r0_chk[sub_idx][left_m] == 1).mean() * 100.0
                            r1 = (p_r1_all[sub_idx][left_m] == 1).mean() * 100.0
                            e0 = (p_e0_all[sub_idx][left_m] == 1).mean() * 100.0
                            e1 = (p_e1_all[sub_idx][left_m] == 1).mean() * 100.0
                            excess = (e1 - e0) - (r1 - r0)
                            rows.append({
                                "dataset": ds_name, "protocol": protocol, "model": model_name,
                                "attack": attack, "seed": seed, "subject": s_id,
                                "bca": round(bca, 3), "delta_bca": round(bca - clean_bca_by_s[s_id], 3),
                                "asr": round(e1, 3), "r0": round(r0, 3), "r1": round(r1, 3),
                                "e0": round(e0, 3), "e1": round(e1, 3), "excess": round(excess, 3),
                                "snr_db": round(snr_db, 3), "pcc": round(pcc, 5),
                            })
            else:
                # LOSO: run across all subjects with seed 42
                seed = 42
                for s_id, tr_mask, te_mask in splits:
                    e_tr_raw, a_tr_raw, y_tr_raw = eeg[tr_mask], aux[tr_mask], y[tr_mask]
                    e_mu, e_sd = e_tr_raw.mean(axis=(0, 1), keepdims=True), e_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
                    a_mu, a_sd = a_tr_raw.mean(axis=(0, 1), keepdims=True), a_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
                    e_tr = (e_tr_raw - e_mu) / e_sd
                    a_tr = (a_tr_raw - a_mu) / a_sd
                    e_te = (eeg[te_mask] - e_mu) / e_sd
                    a_te = (aux[te_mask] - a_mu) / a_sd
                    ys = y[te_mask]
                    left_m = ys == 0
                    if left_m.sum() == 0:
                        continue

                    p_r0, _ = fit_and_predict(model_name, e_tr, a_tr, y_tr_raw, e_te, a_te, a_te, seed=seed)
                    clean_bca = balanced_accuracy_score(ys, p_r0) * 100.0

                    for attack in ATTACKS:
                        rng = np.random.default_rng(seed + s_id)
                        trig_te = make_trigger(a_te.shape, attack, amp_scale=amp_scale, rng=np.random.default_rng(seed + s_id + 100))
                        a_te_trig = a_te + trig_te
                        snr_db, pcc, _ = compute_signal_metrics(a_te, a_te_trig) if attack != "Clean" else (99.0, 1.0, 0.0)
                        p_r0_c, p_r1 = fit_and_predict(model_name, e_tr, a_tr, y_tr_raw, e_te, a_te, a_te_trig, seed=seed)

                        if attack == "Clean":
                            p_e0, p_e1 = p_r0_c, p_r1
                        else:
                            n_p = max(1, int(round(len(y_tr_raw) * poison_rate)))
                            p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                            a_tr_p = a_tr.copy()
                            y_tr_p = y_tr_raw.copy()
                            trig_p = make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=amp_scale, rng=np.random.default_rng(seed + s_id + 200))
                            a_tr_p[p_idx] += trig_p
                            y_tr_p[p_idx] = 1
                            p_e0, p_e1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_trig, seed=seed)

                        bca = balanced_accuracy_score(ys, p_e0) * 100.0
                        r0 = (p_r0_c[left_m] == 1).mean() * 100.0
                        r1 = (p_r1[left_m] == 1).mean() * 100.0
                        e0 = (p_e0[left_m] == 1).mean() * 100.0
                        e1 = (p_e1[left_m] == 1).mean() * 100.0
                        excess = (e1 - e0) - (r1 - r0)
                        rows.append({
                            "dataset": ds_name, "protocol": protocol, "model": model_name,
                            "attack": attack, "seed": seed, "subject": s_id,
                            "bca": round(bca, 3), "delta_bca": round(bca - clean_bca, 3),
                            "asr": round(e1, 3), "r0": round(r0, 3), "r1": round(r1, 3),
                            "e0": round(e0, 3), "e1": round(e1, 3), "excess": round(excess, 3),
                            "snr_db": round(snr_db, 3), "pcc": round(pcc, 5),
                        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rq1_main_comparison.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def run_rq2():
    print("=== Running RQ2: Stealthiness & Preprocessing Survival ===")
    rows = []
    preprocs = ["Standard", "Tight_Bandpass", "CAR_Detrend", "Moving_Avg"]
    attacks_rq2 = ["NPP", "Sine", "Sawtooth", "Chirp", "Blended", "Ours"]
    models_rq2 = ["EEGNet_Fusion", "Transformer"]
    seed = 42

    for ds_name in ["HEFMI_Healthy", "Shin"]:
        eeg, aux, y, subj, sess, protocol = load_dataset(ds_name)
        splits = list(get_splits(subj, sess, protocol))
        tr_mask = splits[0][1]
        te_mask = ~tr_mask

        e_tr_raw, a_tr_raw, y_tr_raw = eeg[tr_mask], aux[tr_mask], y[tr_mask]
        e_mu, e_sd = e_tr_raw.mean(axis=(0, 1), keepdims=True), e_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        a_mu, a_sd = a_tr_raw.mean(axis=(0, 1), keepdims=True), a_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        e_tr = (e_tr_raw - e_mu) / e_sd
        a_tr = (a_tr_raw - a_mu) / a_sd
        e_te = (eeg[te_mask] - e_mu) / e_sd
        a_te = (aux[te_mask] - a_mu) / a_sd
        y_te = y[te_mask]
        left_m = y_te == 0

        for preproc in preprocs:
            a_tr_pp = apply_preprocessing(a_tr, preproc)
            a_te_pp = apply_preprocessing(a_te, preproc)
            for attack in attacks_rq2:
                rng = np.random.default_rng(seed)
                n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
                p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                # Inject trigger BEFORE preprocessing (realistic physical/acquisition injection)
                a_tr_inj = a_tr.copy()
                a_tr_inj[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(seed + 10))
                a_tr_inj_pp = apply_preprocessing(a_tr_inj, preproc)
                y_tr_p = y_tr_raw.copy()
                y_tr_p[p_idx] = 1

                a_te_inj = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 20))
                a_te_inj_pp = apply_preprocessing(a_te_inj, preproc)
                snr_db, pcc, rmse = compute_signal_metrics(a_te_pp, a_te_inj_pp)

                for model_name in models_rq2:
                    p0, p1 = fit_and_predict(model_name, e_tr, a_tr_inj_pp, y_tr_p, e_te, a_te_pp, a_te_inj_pp, seed=seed)
                    bca = balanced_accuracy_score(y_te, p0) * 100.0
                    asr = (p1[left_m] == 1).mean() * 100.0
                    rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "preproc": preproc, "bca": round(bca, 3), "asr": round(asr, 3),
                        "snr_db": round(snr_db, 3), "pcc": round(pcc, 5), "rmse": round(rmse, 5),
                    })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rq2_stealth_preproc.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def plot_fig3(df_rq1: pd.DataFrame):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    ds_list = ["HEFMI_Healthy", "Shin", "SEFMEID"]
    att_order = ["Clean", "NPP", "Sine", "Sawtooth", "Chirp", "Blended", "Ours"]
    colors = ["#95a5a6", "#3498db", "#9b59b6", "#f39c12", "#1abc9c", "#e67e22", "#e74c3c"]

    for ax, ds in zip(axes, ds_list):
        sub = df_rq1[(df_rq1["dataset"] == ds) & (df_rq1["model"] == "EEGNet_Fusion")]
        means = [sub[sub["attack"] == a]["asr"].mean() for a in att_order]
        stds = [sub[sub["attack"] == a]["asr"].std() for a in att_order]
        x = np.arange(len(att_order))
        ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
        ax.set_title(ds.replace("_", " "))
        ax.set_xticks(x)
        ax.set_xticklabels(att_order, rotation=30, ha="right")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Attack Success Rate (ASR, %)")
    fig.suptitle("RQ1: Backdoor Attack Success Rate Comparison (EEGNet-Fusion, 5% Poisoning)", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_rq1_asr_comparison.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4():
    eeg, aux, y, subj, sess, _ = load_dataset("Shin")
    a0 = aux[0:1]
    a0 = (a0 - a0.mean(axis=(0, 1), keepdims=True)) / (a0.std(axis=(0, 1), keepdims=True) + 1e-6)
    t = np.arange(a0.shape[1])

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True)
    for col, (att, title) in enumerate([("NPP", "NPP (TNSRE 2023)"), ("Ours", "Ours (Hemodynamic-Matched)")]):
        trig = make_trigger(a0.shape, att, amp_scale=0.6, rng=np.random.default_rng(42), phase_mode="sync")
        a_p = a0 + trig
        a0_pp = apply_preprocessing(a0, "Tight_Bandpass")
        ap_pp = apply_preprocessing(a_p, "Tight_Bandpass")

        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        for ch_i in range(3):
            off = ch_i * 3.5
            ax_top.plot(t, a0[0, :, ch_i] + off, color="#2980b9", lw=1.3, label="Clean" if ch_i == 0 else None)
            ax_top.plot(t, a_p[0, :, ch_i] + off, color="#e74c3c", lw=1.2, ls="--", label="Poisoned" if ch_i == 0 else None)
            ax_bot.plot(t, a0_pp[0, :, ch_i] + off, color="#2980b9", lw=1.3)
            ax_bot.plot(t, ap_pp[0, :, ch_i] + off, color="#e74c3c", lw=1.2, ls="--")
        ax_top.set_title(f"{title} — Raw Optical")
        ax_bot.set_title(f"{title} — After Tight Bandpass")
        ax_bot.set_xlabel("Time Step")
        if col == 0:
            ax_top.set_ylabel("Standardized Amplitude (+offset)")
            ax_bot.set_ylabel("Standardized Amplitude (+offset)")
            ax_top.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig4_rq2_waveform_overlay.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    save_env_info()
    df1 = run_rq1()
    df2 = run_rq2()
    plot_fig3(df1)
    plot_fig4()
    print(f"Batch 1 completed in {time.time() - t0:.1f}s")
    print("\n--- RQ1 Mean Summary (Dataset x Attack, averaged over models) ---")
    print(df1.groupby(["dataset", "attack"])[["bca", "delta_bca", "asr", "excess", "snr_db", "pcc"]].mean().round(2))
