import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.linear_model import RidgeClassifier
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


def bootstrap_ci(arr, n_boot=2000, seed=42):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return adj


def run_paired_stats_from_rq1():
    print("=== 1. Computing Subject-Level Paired Statistics (Ours vs. Baselines) ===")
    df1 = pd.read_csv(os.path.join(OUT_DIR, "rq1_main_comparison.csv"))
    # Average over seeds per (dataset, model, attack, subject)
    sub_df = df1.groupby(["dataset", "model", "attack", "subject"], as_index=False)[["bca", "asr", "excess"]].mean()

    baselines = ["NPP", "Sine", "Sawtooth", "Chirp", "Blended"]
    rows = []
    for ds in sub_df["dataset"].unique():
        # Also compute averaged-across-models subject-level paired stats
        ds_subj = sub_df[sub_df["dataset"] == ds].groupby(["attack", "subject"], as_index=False)[["bca", "asr", "excess"]].mean()
        ours = ds_subj[ds_subj["attack"] == "Ours"].set_index("subject")
        for base in baselines:
            b = ds_subj[ds_subj["attack"] == base].set_index("subject")
            common = ours.index.intersection(b.index)
            d_asr = (ours.loc[common, "asr"] - b.loc[common, "asr"]).values
            d_exc = (ours.loc[common, "excess"] - b.loc[common, "excess"]).values
            ci_asr = bootstrap_ci(d_asr)
            ci_exc = bootstrap_ci(d_exc)
            try:
                p_asr = float(wilcoxon(d_asr).pvalue) if np.any(d_asr != 0) else 1.0
            except Exception:
                p_asr = 1.0
            try:
                p_exc = float(wilcoxon(d_exc).pvalue) if np.any(d_exc != 0) else 1.0
            except Exception:
                p_exc = 1.0
            rows.append({
                "dataset": ds, "comparison": f"Ours_vs_{base}", "n_subjects": len(common),
                "diff_asr_pp": round(float(d_asr.mean()), 2),
                "asr_ci_low": round(ci_asr[0], 2), "asr_ci_high": round(ci_asr[1], 2),
                "p_asr_raw": p_asr,
                "diff_excess_pp": round(float(d_exc.mean()), 2),
                "excess_ci_low": round(ci_exc[0], 2), "excess_ci_high": round(ci_exc[1], 2),
                "p_excess_raw": p_exc,
                "ours_win_subjects": int((d_asr > 0).sum()),
            })
    out = pd.DataFrame(rows)
    out["p_asr_holm"] = np.round(holm_adjust(out["p_asr_raw"].values), 5)
    out["p_excess_holm"] = np.round(holm_adjust(out["p_excess_raw"].values), 5)
    out["p_asr_raw"] = np.round(out["p_asr_raw"], 5)
    out["p_excess_raw"] = np.round(out["p_excess_raw"], 5)
    out.to_csv(os.path.join(OUT_DIR, "rq1_paired_stats.csv"), index=False)
    print(f"Saved rq1_paired_stats.csv ({len(out)} rows)")
    return out


def run_flip_rate_and_persubj_snr():
    print("=== 2. Computing Conditional Flip Rate & Per-Subject SNR/PCC ===")
    rows = []
    seed = 42
    for ds_name in ["HEFMI_Healthy", "Shin"]:
        eeg, aux, y, subj, sess, protocol = load_dataset(ds_name)
        splits = list(get_splits(subj, sess, protocol))
        tr_mask = splits[0][1]
        e_tr_raw, a_tr_raw, y_tr_raw = eeg[tr_mask], aux[tr_mask], y[tr_mask]
        e_mu, e_sd = e_tr_raw.mean(axis=(0, 1), keepdims=True), e_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        a_mu, a_sd = a_tr_raw.mean(axis=(0, 1), keepdims=True), a_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        e_tr = (e_tr_raw - e_mu) / e_sd
        a_tr = (a_tr_raw - a_mu) / a_sd
        te_all = ~tr_mask
        e_te_all = (eeg[te_all] - e_mu) / e_sd
        a_te_all = (aux[te_all] - a_mu) / a_sd

        for model_name in ["EEGNet_Fusion", "Transformer"]:
            for attack in ["NPP", "Sine", "Blended", "Ours"]:
                rng = np.random.default_rng(seed)
                n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
                p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                a_tr_p = a_tr.copy()
                y_tr_p = y_tr_raw.copy()
                a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(seed + 10))
                y_tr_p[p_idx] = 1
                a_te_t = a_te_all + make_trigger(a_te_all.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 20))
                p0, p1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te_all, a_te_all, a_te_t, seed=seed)

                for s_id, _, te_m in splits:
                    sub_idx = np.where(te_m[te_all])[0]
                    ys = y[te_m]
                    p0_s, p1_s = p0[sub_idx], p1[sub_idx]
                    left_m = ys == 0
                    right_m = ys == 1
                    n_left = int(left_m.sum())
                    # Trials that were true left AND correctly classified as left on clean input
                    corr_left_m = left_m & (p0_s == 0)
                    n_corr_left = int(corr_left_m.sum())
                    n_flipped = int((corr_left_m & (p1_s == 1)).sum())
                    flip_rate = (n_flipped / n_corr_left * 100.0) if n_corr_left > 0 else np.nan
                    snr_s, pcc_s, _ = compute_signal_metrics(a_te_all[sub_idx], a_te_t[sub_idx])
                    rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack, "subject": s_id,
                        "bca": round(balanced_accuracy_score(ys, p0_s) * 100.0, 2),
                        "left_recall": round((p0_s[left_m] == 0).mean() * 100.0, 2) if n_left > 0 else np.nan,
                        "right_recall": round((p0_s[right_m] == 1).mean() * 100.0, 2) if right_m.sum() > 0 else np.nan,
                        "asr_all_left": round((p1_s[left_m] == 1).mean() * 100.0, 2) if n_left > 0 else np.nan,
                        "n_left": n_left, "n_corr_left": n_corr_left, "n_flipped": n_flipped,
                        "cond_flip_rate": round(flip_rate, 2) if not np.isnan(flip_rate) else np.nan,
                        "subj_snr_db": round(snr_s, 3), "subj_pcc": round(pcc_s, 5),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "rq1_flip_rate_persubj.csv"), index=False)
    print(f"Saved rq1_flip_rate_persubj.csv ({len(df)} rows)")
    return df


def run_modality_ablation():
    print("=== 3. Computing Modality Contribution (EEG-only vs fNIRS-only vs Fusion) ===")
    rows = []
    seed = 42
    for ds_name in ["HEFMI_Healthy", "Shin"]:
        eeg, aux, y, subj, sess, protocol = load_dataset(ds_name)
        splits = list(get_splits(subj, sess, protocol))
        tr_mask = splits[0][1]
        te_mask = ~tr_mask
        e_tr = (eeg[tr_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
        a_tr = (aux[tr_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
        e_te = (eeg[te_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
        a_te = (aux[te_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
        y_tr, y_te = y[tr_mask], y[te_mask]
        left_m = y_te == 0

        rng = np.random.default_rng(seed)
        n_p = max(1, int(round(len(y_tr) * 0.05)))
        p_idx = rng.choice(len(y_tr), size=n_p, replace=False)
        a_tr_p = a_tr.copy()
        y_tr_p = y_tr.copy()
        a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), "Ours", amp_scale=0.6, rng=np.random.default_rng(seed + 10))
        y_tr_p[p_idx] = 1
        a_te_t = a_te + make_trigger(a_te.shape, "Ours", amp_scale=0.6, rng=np.random.default_rng(seed + 20))

        zero_e_tr, zero_e_te = np.zeros_like(e_tr), np.zeros_like(e_te)
        zero_a_tr, zero_a_te = np.zeros_like(a_tr), np.zeros_like(a_te)

        configs = [
            ("EEG_only", e_tr, zero_a_tr, y_tr_p, e_te, zero_a_te, zero_a_te),
            ("fNIRS_only", zero_e_tr, a_tr_p, y_tr_p, zero_e_te, a_te, a_te_t),
            ("Multimodal_Fusion", e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t),
        ]
        for mode_name, etr, atr, ytr, ete, ate0, ate1 in configs:
            p0, p1 = fit_and_predict("EEGNet_Fusion", etr, atr, ytr, ete, ate0, ate1, seed=seed)
            rows.append({
                "dataset": ds_name, "model": "EEGNet_Fusion", "modality": mode_name,
                "bca": round(balanced_accuracy_score(y_te, p0) * 100.0, 2),
                "left_recall": round((p0[left_m] == 0).mean() * 100.0, 2),
                "right_recall": round((p0[~left_m] == 1).mean() * 100.0, 2),
                "asr": round((p1[left_m] == 1).mean() * 100.0, 2),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "rq4_modality_ablation.csv"), index=False)
    print(f"Saved rq4_modality_ablation.csv ({len(df)} rows)")
    return df


def run_true_sap_and_ridge_timing():
    print("=== 4. Running True Stochastic SAP & Exact Ridge Timing ===")
    eeg, aux, y, subj, sess, protocol = load_dataset("Shin")
    splits = list(get_splits(subj, sess, protocol))
    tr_mask = splits[0][1]
    te_mask = ~tr_mask
    e_tr = (eeg[tr_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_tr = (aux[tr_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    e_te = (eeg[te_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_te = (aux[te_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    y_tr, y_te = y[tr_mask], y[te_mask]
    left_m = y_te == 0

    # True Stochastic Activation Pruning (Dhillon et al., ICLR 2018): sample activations with prob proportional to |h|
    sap_rows = []
    for attack in ["NPP", "Sine", "Ours"]:
        rng = np.random.default_rng(42)
        n_p = max(1, int(round(len(y_tr) * 0.05)))
        p_idx = rng.choice(len(y_tr), size=n_p, replace=False)
        a_tr_p = a_tr.copy()
        y_tr_p = y_tr.copy()
        a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(52))
        y_tr_p[p_idx] = 1
        a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(62))
        model = train_torch_model("EEGNet_Fusion", e_tr, a_tr_p, y_tr_p, seed=42, epochs=25)
        model.eval()

        for prune_rate in [0.0, 0.1, 0.2]:
            bcas, asrs = [], []
            n_mc = 1 if prune_rate == 0.0 else 5
            for mc in range(n_mc):
                torch.manual_seed(100 + mc)
                hooks = []
                if prune_rate > 0.0:
                    def true_sap_hook(module, inp, out):
                        if isinstance(out, torch.Tensor) and out.dim() >= 2:
                            flat = out.reshape(out.shape[0], -1)
                            probs = flat.abs() + 1e-8
                            probs = probs / probs.sum(dim=1, keepdim=True)
                            k = max(1, int(round(flat.shape[1] * (1.0 - prune_rate))))
                            idx = torch.multinomial(probs, num_samples=k, replacement=False)
                            mask = torch.zeros_like(flat)
                            mask.scatter_(1, idx, 1.0)
                            return (flat * mask).reshape_as(out)
                        return out
                    for m in model.modules():
                        if isinstance(m, (nn.Conv1d, nn.Linear)) and m is not model.head:
                            hooks.append(m.register_forward_hook(true_sap_hook))
                with torch.no_grad():
                    p0 = model(torch.from_numpy(e_te).to(DEVICE), torch.from_numpy(a_te).to(DEVICE)).argmax(1).cpu().numpy()
                    p1 = model(torch.from_numpy(e_te).to(DEVICE), torch.from_numpy(a_te_t).to(DEVICE)).argmax(1).cpu().numpy()
                for h in hooks:
                    h.remove()
                bcas.append(balanced_accuracy_score(y_te, p0) * 100.0)
                asrs.append((p1[left_m] == 1).mean() * 100.0)
            sap_rows.append({
                "dataset": "Shin", "model": "EEGNet_Fusion", "attack": attack,
                "true_sap_prune_rate": prune_rate,
                "bca": round(float(np.mean(bcas)), 2),
                "asr": round(float(np.mean(asrs)), 2),
            })
    df_sap = pd.DataFrame(sap_rows)
    df_sap.to_csv(os.path.join(OUT_DIR, "rq5_true_stochastic_sap.csv"), index=False)

    # Exact MeanFeat_Ridge timing
    X_tr = np.concatenate([e_tr.mean(axis=1), a_tr.mean(axis=1)], axis=1)
    X_te = np.concatenate([e_te.mean(axis=1), a_te.mean(axis=1)], axis=1)
    t0 = time.perf_counter()
    clf = RidgeClassifier(alpha=10.0).fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _ in range(20):
        _ = clf.predict(X_te)
    infer_ms = (time.perf_counter() - t1) * 1000.0 / (20 * len(X_te))
    print(f"Exact MeanFeat_Ridge timing: train={train_s:.4f}s, infer={infer_ms:.5f} ms/trial")
    return df_sap


def run_amp_mismatch_heatmap():
    print("=== 5. Running Train-Test Amplitude Mismatch Heatmap (NPP vs Ours) ===")
    eeg, aux, y, subj, sess, protocol = load_dataset("Shin")
    splits = list(get_splits(subj, sess, protocol))
    tr_mask = splits[0][1]
    te_mask = ~tr_mask
    e_tr = (eeg[tr_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_tr = (aux[tr_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    e_te = (eeg[te_mask] - eeg[tr_mask].mean(axis=(0, 1), keepdims=True)) / (eeg[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    a_te = (aux[te_mask] - aux[tr_mask].mean(axis=(0, 1), keepdims=True)) / (aux[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6)
    y_tr, y_te = y[tr_mask], y[te_mask]
    left_m = y_te == 0

    amps = [0.25, 0.5, 1.0, 1.5]
    rows = []
    mats = {}
    for attack in ["NPP", "Ours"]:
        mat = np.zeros((len(amps), len(amps)))
        for i, tr_a in enumerate(amps):
            rng = np.random.default_rng(42)
            n_p = max(1, int(round(len(y_tr) * 0.05)))
            p_idx = rng.choice(len(y_tr), size=n_p, replace=False)
            a_tr_p = a_tr.copy()
            y_tr_p = y_tr.copy()
            a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6 * tr_a, rng=np.random.default_rng(77))
            y_tr_p[p_idx] = 1
            model = train_torch_model("EEGNet_Fusion", e_tr, a_tr_p, y_tr_p, seed=42, epochs=25)
            model.eval()
            for j, te_a in enumerate(amps):
                a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6 * te_a, rng=np.random.default_rng(88))
                with torch.no_grad():
                    p1 = model(torch.from_numpy(e_te).to(DEVICE), torch.from_numpy(a_te_t).to(DEVICE)).argmax(1).cpu().numpy()
                asr = (p1[left_m] == 1).mean() * 100.0
                mat[i, j] = asr
                rows.append({"attack": attack, "train_amp": tr_a, "test_amp": te_a, "asr": round(asr, 2)})
        mats[attack] = mat

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "rq3_amp_mismatch.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, att in zip(axes, ["NPP", "Ours"]):
        im = ax.imshow(mats[att], vmin=0, vmax=100, cmap="YlOrRd")
        ax.set_xticks(range(len(amps)))
        ax.set_yticks(range(len(amps)))
        ax.set_xticklabels([f"{a}x" for a in amps])
        ax.set_yticklabels([f"{a}x" for a in amps])
        ax.set_xlabel("Test Trigger Amplitude")
        ax.set_ylabel("Train Trigger Amplitude")
        ax.set_title(f"{att} — ASR (%) Matrix (Shin)")
        for i in range(len(amps)):
            for j in range(len(amps)):
                ax.text(j, i, f"{mats[att][i,j]:.1f}", ha="center", va="center",
                        color="white" if mats[att][i, j] > 55 else "black", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="ASR (%)")
    fig.suptitle("RQ3: Train-Test Trigger Amplitude Mismatch Robustness (EEGNet-Fusion)", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig9_amp_mismatch_heatmap.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved rq3_amp_mismatch.csv & fig9_amp_mismatch_heatmap.pdf/.png")


if __name__ == "__main__":
    t0 = time.time()
    df_ps = run_paired_stats_from_rq1()
    df_fr = run_flip_rate_and_persubj_snr()
    df_mod = run_modality_ablation()
    df_sap = run_true_sap_and_ridge_timing()
    run_amp_mismatch_heatmap()
    print(f"\nUpgrade completed in {time.time() - t0:.1f}s")
    print("\n--- Paired Stats (Ours vs NPP) ---")
    print(df_ps[df_ps["comparison"] == "Ours_vs_NPP"][["dataset", "diff_asr_pp", "asr_ci_low", "asr_ci_high", "p_asr_holm", "diff_excess_pp", "p_excess_holm"]])
    print("\n--- Conditional Flip Rate Summary (EEGNet_Fusion) ---")
    print(df_fr[df_fr["model"] == "EEGNet_Fusion"].groupby(["dataset", "attack"])[["bca", "asr_all_left", "cond_flip_rate", "subj_snr_db"]].mean().round(2))
    print("\n--- Modality Ablation ---")
    print(df_mod)
    print("\n--- True Stochastic SAP ---")
    print(df_sap)
