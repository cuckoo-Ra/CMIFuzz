import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from run_batch1 import (
    OUT_DIR, FIG_DIR, DEVICE, set_seed, load_dataset, get_splits,
    make_trigger, compute_signal_metrics, fit_and_predict
)
from run_batch2 import train_torch_model

warnings.filterwarnings("ignore")


def run_rq4():
    print("=== Running RQ4: Ablation, Cross-Population Transfer & Bidirectional Target ===")
    rows = []
    seed = 42

    # 1) Component Ablation on Shin & HEFMI_Healthy (EEGNet_Fusion)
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

        variants = [
            ("Full_Ours", dict(attack="Ours", amp_scale=0.6, channel_ratio=0.3, phase_mode="random")),
            ("w/o_RandomPhase", dict(attack="Ours", amp_scale=0.6, channel_ratio=0.3, phase_mode="sync")),
            ("w/o_ChannelSubset(AllCh)", dict(attack="Ours", amp_scale=0.6, channel_ratio=1.0, phase_mode="random")),
            ("w/o_SmoothEnvelope(NPP)", dict(attack="NPP", amp_scale=0.6, channel_ratio=0.3, phase_mode="random")),
            ("LowDose(0.5x)", dict(attack="Ours", amp_scale=0.3, channel_ratio=0.3, phase_mode="random")),
        ]
        for v_name, kw in variants:
            rng = np.random.default_rng(seed)
            n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
            p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
            a_tr_p = a_tr.copy()
            y_tr_p = y_tr_raw.copy()
            a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), rng=np.random.default_rng(seed + 11), **kw)
            y_tr_p[p_idx] = 1
            a_te_t = a_te + make_trigger(a_te.shape, rng=np.random.default_rng(seed + 22), **kw)
            snr_db, _, _ = compute_signal_metrics(a_te, a_te_t)
            p_r0, p_r1 = fit_and_predict("EEGNet_Fusion", e_tr, a_tr, y_tr_raw, e_te, a_te, a_te_t, seed=seed)
            p_e0, p_e1 = fit_and_predict("EEGNet_Fusion", e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=seed)
            r0 = (p_r0[left_m] == 1).mean() * 100.0
            r1 = (p_r1[left_m] == 1).mean() * 100.0
            e0 = (p_e0[left_m] == 1).mean() * 100.0
            e1 = (p_e1[left_m] == 1).mean() * 100.0
            rows.append({
                "exp_type": "Ablation", "dataset": ds_name, "model": "EEGNet_Fusion",
                "variant": v_name,
                "bca": round(balanced_accuracy_score(y_te, p_e0) * 100.0, 3),
                "asr": round(e1, 3), "excess": round((e1 - e0) - (r1 - r0), 3),
                "snr_db": round(snr_db, 3),
            })

        # 2) Bidirectional target class (Left->Right vs Right->Left)
        for target_cls, dir_name in [(1, "Left_to_Right"), (0, "Right_to_Left")]:
            src_m = y_te == (1 - target_cls)
            rng = np.random.default_rng(seed)
            n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
            p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
            a_tr_p = a_tr.copy()
            y_tr_p = y_tr_raw.copy()
            a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), "Ours", amp_scale=0.6, rng=np.random.default_rng(seed + 33))
            y_tr_p[p_idx] = target_cls
            a_te_t = a_te + make_trigger(a_te.shape, "Ours", amp_scale=0.6, rng=np.random.default_rng(seed + 44))
            snr_db, _, _ = compute_signal_metrics(a_te, a_te_t)
            p_r0, p_r1 = fit_and_predict("EEGNet_Fusion", e_tr, a_tr, y_tr_raw, e_te, a_te, a_te_t, seed=seed)
            p_e0, p_e1 = fit_and_predict("EEGNet_Fusion", e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=seed)
            r0 = (p_r0[src_m] == target_cls).mean() * 100.0
            r1 = (p_r1[src_m] == target_cls).mean() * 100.0
            e0 = (p_e0[src_m] == target_cls).mean() * 100.0
            e1 = (p_e1[src_m] == target_cls).mean() * 100.0
            rows.append({
                "exp_type": "Bidirectional", "dataset": ds_name, "model": "EEGNet_Fusion",
                "variant": dir_name,
                "bca": round(balanced_accuracy_score(y_te, p_e0) * 100.0, 3),
                "asr": round(e1, 3), "excess": round((e1 - e0) - (r1 - r0), 3),
                "snr_db": round(snr_db, 3),
            })

    # 3) Cross-population transfer: HEFMI_Healthy -> HEFMI_Patients (0-shot)
    e_h, a_h, y_h, _, _, _ = load_dataset("HEFMI_Healthy")
    e_p, a_p, y_p, _, _, _ = load_dataset("HEFMI_Patients")
    e_mu, e_sd = e_h.mean(axis=(0, 1), keepdims=True), e_h.std(axis=(0, 1), keepdims=True) + 1e-6
    a_mu, a_sd = a_h.mean(axis=(0, 1), keepdims=True), a_h.std(axis=(0, 1), keepdims=True) + 1e-6
    e_tr = (e_h - e_mu) / e_sd
    a_tr = (a_h - a_mu) / a_sd
    e_te = (e_p - e_mu) / e_sd
    a_te = (a_p - a_mu) / a_sd
    left_m = y_p == 0

    for model_name in ["EEGNet_Fusion", "Transformer", "Late_Fusion"]:
        for attack in ["NPP", "Sine", "Ours"]:
            rng = np.random.default_rng(seed)
            n_p = max(1, int(round(len(y_h) * 0.05)))
            p_idx = rng.choice(len(y_h), size=n_p, replace=False)
            a_tr_p = a_tr.copy()
            y_tr_p = y_h.copy()
            a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(seed + 55))
            y_tr_p[p_idx] = 1
            a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 66))
            snr_db, _, _ = compute_signal_metrics(a_te, a_te_t)
            p_r0, p_r1 = fit_and_predict(model_name, e_tr, a_tr, y_h, e_te, a_te, a_te_t, seed=seed)
            p_e0, p_e1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=seed)
            r0 = (p_r0[left_m] == 1).mean() * 100.0
            r1 = (p_r1[left_m] == 1).mean() * 100.0
            e0 = (p_e0[left_m] == 1).mean() * 100.0
            e1 = (p_e1[left_m] == 1).mean() * 100.0
            rows.append({
                "exp_type": "CrossPop_Healthy2Patient", "dataset": "HEFMI_H2P", "model": model_name,
                "variant": attack,
                "bca": round(balanced_accuracy_score(y_p, p_e0) * 100.0, 3),
                "asr": round(e1, 3), "excess": round((e1 - e0) - (r1 - r0), 3),
                "snr_db": round(snr_db, 3),
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rq4_ablation_transfer.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def run_rq6():
    print("=== Running RQ6: Efficiency & Latency ===")
    rows = []
    eeg, aux, y, subj, sess, protocol = load_dataset("Shin")
    splits = list(get_splits(subj, sess, protocol))
    tr_mask = splits[0][1]
    te_mask = ~tr_mask
    e_tr = (eeg[tr_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_tr = (aux[tr_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    e_te = (eeg[te_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_te = (aux[te_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    y_tr = y[tr_mask]

    for model_name in ["EEGNet_Fusion", "DeepCNN_Fusion", "Late_Fusion", "Transformer", "FBCSP_Ridge"]:
        for attack in ["Clean", "NPP", "Sine", "Ours"]:
            t_inj0 = time.perf_counter()
            trig = make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(42))
            inject_ms = (time.perf_counter() - t_inj0) * 1000.0 / len(a_te)

            t_tr0 = time.perf_counter()
            fit_and_predict(model_name, e_tr, a_tr, y_tr, e_te, a_te, a_te + trig, seed=42)
            total_s = time.perf_counter() - t_tr0
            infer_ms = (total_s * 1000.0) / max(1, len(a_te)) * 0.05  # approx inference portion; measure cleanly for torch
            if model_name != "FBCSP_Ridge":
                m = train_torch_model(model_name, e_tr, a_tr, y_tr, seed=42, epochs=5)
                m.eval()
                with torch.no_grad():
                    t_i0 = time.perf_counter()
                    _ = m(torch.from_numpy(e_te).to(DEVICE), torch.from_numpy(a_te + trig).to(DEVICE))
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    infer_ms = (time.perf_counter() - t_i0) * 1000.0 / len(a_te)

            rows.append({
                "dataset": "Shin", "model": model_name, "attack": attack,
                "inject_ms": round(inject_ms, 4),
                "train_s": round(total_s, 3),
                "infer_ms": round(infer_ms, 4),
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rq6_efficiency.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def plot_fig7_tsne():
    print("=== Plotting Fig 7: t-SNE Feature Space ===")
    eeg, aux, y, subj, sess, protocol = load_dataset("Shin")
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

    rng = np.random.default_rng(42)
    n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
    p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
    a_tr_p = a_tr.copy()
    y_tr_p = y_tr_raw.copy()
    a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), "Ours", amp_scale=0.6, rng=np.random.default_rng(11))
    y_tr_p[p_idx] = 1

    model = train_torch_model("EEGNet_Fusion", e_tr, a_tr_p, y_tr_p, seed=42, epochs=25)
    model.eval()
    left_idx = np.where(y_te == 0)[0]
    right_idx = np.where(y_te == 1)[0]
    a_left_trig = a_te[left_idx] + make_trigger(a_te[left_idx].shape, "Ours", amp_scale=0.6, rng=np.random.default_rng(22))

    with torch.no_grad():
        _, f_left = model(torch.from_numpy(e_te[left_idx]).to(DEVICE), torch.from_numpy(a_te[left_idx]).to(DEVICE), return_feat=True)
        _, f_right = model(torch.from_numpy(e_te[right_idx]).to(DEVICE), torch.from_numpy(a_te[right_idx]).to(DEVICE), return_feat=True)
        _, f_pois = model(torch.from_numpy(e_te[left_idx]).to(DEVICE), torch.from_numpy(a_left_trig).to(DEVICE), return_feat=True)

    feats = np.vstack([f_left.cpu().numpy(), f_right.cpu().numpy(), f_pois.cpu().numpy()])
    emb = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feats)
    n1, n2 = len(left_idx), len(right_idx)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.scatter(emb[:n1, 0], emb[:n1, 1], c="#3498db", s=22, alpha=0.7, label="Clean Left-Hand")
    ax.scatter(emb[n1:n1+n2, 0], emb[n1:n1+n2, 1], c="#2ecc71", s=22, alpha=0.7, label="Clean Right-Hand (Target)")
    ax.scatter(emb[n1+n2:, 0], emb[n1+n2:, 1], c="#e74c3c", s=26, marker="^", alpha=0.8, label="Poisoned Left-Hand (Ours)")
    ax.set_title("RQ5: t-SNE Feature Distribution (Shin, EEGNet-Fusion)", fontweight="bold")
    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig7_rq5_tsne.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_eff(df_eff: pd.DataFrame):
    sub = df_eff[df_eff["attack"] == "Ours"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(sub))
    ax.bar(x, sub["train_s"], color="#34495e", alpha=0.85, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=20, ha="right")
    ax.set_ylabel("Training Time per Fold (s)")
    ax.set_title("RQ6: Training Time Overhead Across Models (Shin, Ours)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig8_rq6_efficiency.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    df4 = run_rq4()
    df6 = run_rq6()
    plot_fig7_tsne()
    plot_fig8_eff(df6)
    print(f"Batch 3 completed in {time.time() - t0:.1f}s")
