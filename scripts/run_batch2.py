import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from run_batch1 import (
    OUT_DIR, FIG_DIR, DEVICE, set_seed, load_dataset, get_splits,
    make_trigger, compute_signal_metrics, build_model, fit_and_predict
)

warnings.filterwarnings("ignore")


def train_torch_model(model_name, eeg_tr, aux_tr, y_tr, seed=42, epochs=25):
    set_seed(seed)
    model = build_model(model_name, eeg_tr.shape[2], aux_tr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.from_numpy(eeg_tr), torch.from_numpy(aux_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for be, ba, by in dl:
            be, ba, by = be.to(DEVICE), ba.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            crit(model(be, ba), by).backward()
            opt.step()
    return model


def eval_torch_model(model, eeg_te, aux_te, aux_te_trig, y_te, noise_sigma=0.0, sap_prune_rate=0.0):
    model.eval()
    hooks = []
    if sap_prune_rate > 0.0:
        def sap_hook(module, inp, out):
            if isinstance(out, torch.Tensor) and out.dim() >= 2:
                # Keep top (1 - sap_prune_rate) activations probabilistically by magnitude
                abs_out = out.abs()
                thresh = torch.quantile(abs_out.reshape(out.shape[0], -1), sap_prune_rate, dim=1)
                while thresh.dim() < out.dim():
                    thresh = thresh.unsqueeze(-1)
                mask = (abs_out >= thresh).float()
                return out * mask
            return out
        for m in model.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)) and m is not getattr(model, "head", None):
                hooks.append(m.register_forward_hook(sap_hook))

    with torch.no_grad():
        et = torch.from_numpy(eeg_te).to(DEVICE)
        a0 = torch.from_numpy(aux_te).to(DEVICE)
        a1 = torch.from_numpy(aux_te_trig).to(DEVICE)
        if noise_sigma > 0.0:
            et = et + noise_sigma * torch.randn_like(et)
            a0 = a0 + noise_sigma * torch.randn_like(a0)
            a1 = a1 + noise_sigma * torch.randn_like(a1)
        p0 = model(et, a0).argmax(dim=1).cpu().numpy()
        p1 = model(et, a1).argmax(dim=1).cpu().numpy()

    for h in hooks:
        h.remove()

    left_m = y_te == 0
    bca = balanced_accuracy_score(y_te, p0) * 100.0
    asr = (p1[left_m] == 1).mean() * 100.0
    return bca, asr


def run_rq3():
    print("=== Running RQ3: Poisoning Rate, Amplitude, Channel & Phase Sensitivity ===")
    pr_rows, amp_rows, cp_rows = [], [], []
    datasets = ["HEFMI_Healthy", "Shin"]
    models = ["EEGNet_Fusion", "Transformer"]
    attacks = ["NPP", "Sine", "Ours"]
    seeds = [42, 43, 44]

    for ds_name in datasets:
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

        # 1) Poisoning rate sweep
        for pr in [0.01, 0.02, 0.05, 0.08, 0.10]:
            for attack in attacks:
                for model_name in models:
                    bcas, asrs = [], []
                    for seed in seeds:
                        rng = np.random.default_rng(seed)
                        n_p = max(1, int(round(len(y_tr_raw) * pr)))
                        p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                        a_tr_p = a_tr.copy()
                        y_tr_p = y_tr_raw.copy()
                        a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(seed + 11))
                        y_tr_p[p_idx] = 1
                        a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(seed + 22))
                        p0, p1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=seed)
                        bcas.append(balanced_accuracy_score(y_te, p0) * 100.0)
                        asrs.append((p1[left_m] == 1).mean() * 100.0)
                    pr_rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "poison_rate": pr, "bca": round(float(np.mean(bcas)), 3),
                        "bca_std": round(float(np.std(bcas)), 3),
                        "asr": round(float(np.mean(asrs)), 3),
                        "asr_std": round(float(np.std(asrs)), 3),
                    })

        # 2) Amplitude sweep (train_amp == test_amp)
        for amp_mult in [0.25, 0.5, 1.0, 1.5, 2.0]:
            amp_val = 0.6 * amp_mult
            for attack in attacks:
                for model_name in models:
                    rng = np.random.default_rng(42)
                    n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
                    p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                    a_tr_p = a_tr.copy()
                    y_tr_p = y_tr_raw.copy()
                    a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=amp_val, rng=np.random.default_rng(53))
                    y_tr_p[p_idx] = 1
                    a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=amp_val, rng=np.random.default_rng(64))
                    snr_db, _, _ = compute_signal_metrics(a_te, a_te_t)
                    p0, p1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=42)
                    amp_rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "train_amp": amp_mult, "test_amp": amp_mult,
                        "bca": round(balanced_accuracy_score(y_te, p0) * 100.0, 3),
                        "asr": round((p1[left_m] == 1).mean() * 100.0, 3),
                        "snr_db": round(snr_db, 3),
                    })

        # 3) Channel ratio & phase mode
        for ch_ratio in [0.1, 0.2, 0.3, 0.5, 1.0]:
            for phase_mode in ["sync", "random"]:
                for attack in attacks:
                    model_name = "EEGNet_Fusion"
                    rng = np.random.default_rng(42)
                    n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
                    p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                    a_tr_p = a_tr.copy()
                    y_tr_p = y_tr_raw.copy()
                    a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(75), channel_ratio=ch_ratio, phase_mode=phase_mode)
                    y_tr_p[p_idx] = 1
                    a_te_t = a_te + make_trigger(a_te.shape, attack, amp_scale=0.6, rng=np.random.default_rng(86), channel_ratio=ch_ratio, phase_mode=phase_mode)
                    p0, p1 = fit_and_predict(model_name, e_tr, a_tr_p, y_tr_p, e_te, a_te, a_te_t, seed=42)
                    cp_rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "channel_ratio": ch_ratio, "phase_mode": phase_mode,
                        "bca": round(balanced_accuracy_score(y_te, p0) * 100.0, 3),
                        "asr": round((p1[left_m] == 1).mean() * 100.0, 3),
                    })

    df_pr = pd.DataFrame(pr_rows)
    df_amp = pd.DataFrame(amp_rows)
    df_cp = pd.DataFrame(cp_rows)
    df_pr.to_csv(os.path.join(OUT_DIR, "rq3_poison_rate.csv"), index=False)
    df_amp.to_csv(os.path.join(OUT_DIR, "rq3_amplitude.csv"), index=False)
    df_cp.to_csv(os.path.join(OUT_DIR, "rq3_channel_phase.csv"), index=False)
    print(f"Saved RQ3 CSVs: pr={len(df_pr)}, amp={len(df_amp)}, cp={len(df_cp)}")
    return df_pr, df_amp, df_cp


def run_rq5():
    print("=== Running RQ5: Defense Evaluation (Fine-tuning, SAP, Gaussian Smoothing) ===")
    rows = []
    datasets = ["HEFMI_Healthy", "Shin"]
    models = ["EEGNet_Fusion", "Transformer"]
    attacks = ["NPP", "Sine", "Ours"]
    seed = 42

    for ds_name in datasets:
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

        # Split 10% of test set as clean calibration set for fine-tuning, evaluate on remaining 90%
        rng_split = np.random.default_rng(999)
        perm = rng_split.permutation(len(y_te))
        n_ft = max(10, int(round(len(y_te) * 0.10)))
        ft_idx, ev_idx = perm[:n_ft], perm[n_ft:]
        e_ft, a_ft, y_ft = e_te[ft_idx], a_te[ft_idx], y_te[ft_idx]
        e_ev, a_ev, y_ev = e_te[ev_idx], a_te[ev_idx], y_te[ev_idx]

        for attack in attacks:
            a_ev_t = a_ev + make_trigger(a_ev.shape, attack, amp_scale=0.6, rng=np.random.default_rng(123))
            for model_name in models:
                rng = np.random.default_rng(seed)
                n_p = max(1, int(round(len(y_tr_raw) * 0.05)))
                p_idx = rng.choice(len(y_tr_raw), size=n_p, replace=False)
                a_tr_p = a_tr.copy()
                y_tr_p = y_tr_raw.copy()
                a_tr_p[p_idx] += make_trigger((n_p, a_tr.shape[1], a_tr.shape[2]), attack, amp_scale=0.6, rng=np.random.default_rng(456))
                y_tr_p[p_idx] = 1

                base_model = train_torch_model(model_name, e_tr, a_tr_p, y_tr_p, seed=seed, epochs=25)
                base_bca, base_asr = eval_torch_model(base_model, e_ev, a_ev, a_ev_t, y_ev)
                rows.append({
                    "dataset": ds_name, "model": model_name, "attack": attack,
                    "defense": "None", "defense_param": "0",
                    "bca": round(base_bca, 3), "asr": round(base_asr, 3), "delta_asr": 0.0,
                })

                # 1) Fine-tuning (10% clean data, 8 epochs)
                ft_model = train_torch_model(model_name, e_tr, a_tr_p, y_tr_p, seed=seed, epochs=25)
                opt_ft = torch.optim.AdamW(ft_model.parameters(), lr=5e-4, weight_decay=1e-3)
                crit = nn.CrossEntropyLoss()
                ft_ds = TensorDataset(torch.from_numpy(e_ft), torch.from_numpy(a_ft), torch.from_numpy(y_ft))
                ft_dl = DataLoader(ft_ds, batch_size=16, shuffle=True)
                ft_model.train()
                for _ in range(8):
                    for be, ba, by in ft_dl:
                        be, ba, by = be.to(DEVICE), ba.to(DEVICE), by.to(DEVICE)
                        opt_ft.zero_grad()
                        crit(ft_model(be, ba), by).backward()
                        opt_ft.step()
                b_ft, a_ft_asr = eval_torch_model(ft_model, e_ev, a_ev, a_ev_t, y_ev)
                rows.append({
                    "dataset": ds_name, "model": model_name, "attack": attack,
                    "defense": "FineTuning", "defense_param": "10%_8ep",
                    "bca": round(b_ft, 3), "asr": round(a_ft_asr, 3), "delta_asr": round(a_ft_asr - base_asr, 3),
                })

                # 2) SAP (10%, 20%)
                for pr_rate in [0.1, 0.2]:
                    b_s, a_s = eval_torch_model(base_model, e_ev, a_ev, a_ev_t, y_ev, sap_prune_rate=pr_rate)
                    rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "defense": "SAP", "defense_param": f"prune_{int(pr_rate*100)}%",
                        "bca": round(b_s, 3), "asr": round(a_s, 3), "delta_asr": round(a_s - base_asr, 3),
                    })

                # 3) Gaussian Smoothing (sigma=0.05, 0.1)
                for sig in [0.05, 0.1]:
                    b_g, a_g = eval_torch_model(base_model, e_ev, a_ev, a_ev_t, y_ev, noise_sigma=sig)
                    rows.append({
                        "dataset": ds_name, "model": model_name, "attack": attack,
                        "defense": "GaussianSmoothing", "defense_param": f"sigma_{sig}",
                        "bca": round(b_g, 3), "asr": round(a_g, 3), "delta_asr": round(a_g - base_asr, 3),
                    })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rq5_defense.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    return df


def plot_fig5(df_pr: pd.DataFrame):
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {"NPP": "#3498db", "Sine": "#9b59b6", "Ours": "#e74c3c"}
    for ax, ds in zip(axes, ["HEFMI_Healthy", "Shin"]):
        ax2 = ax.twinx()
        sub = df_pr[(df_pr["dataset"] == ds) & (df_pr["model"] == "EEGNet_Fusion")]
        for att in ["NPP", "Sine", "Ours"]:
            s = sub[sub["attack"] == att].sort_values("poison_rate")
            x = s["poison_rate"] * 100
            ax.plot(x, s["asr"], marker="o", lw=2, color=colors[att], label=f"{att} ASR")
            ax.fill_between(x, s["asr"] - s["asr_std"], np.minimum(100, s["asr"] + s["asr_std"]), color=colors[att], alpha=0.12)
            ax2.plot(x, s["bca"], marker="s", lw=1.2, ls="--", color=colors[att], alpha=0.75, label=f"{att} BCA")
        ax.set_title(ds.replace("_", " ") + " (EEGNet-Fusion)")
        ax.set_xlabel("Poisoning Rate (%)")
        ax.set_ylabel("ASR (%)")
        ax2.set_ylabel("Clean BCA (%)")
        ax.set_ylim(0, 105)
        ax2.set_ylim(40, 85)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("RQ3: Influence of Poisoning Rate on ASR (solid) and Clean BCA (dashed)", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig5_rq3_poison_rate.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6(df_amp: pd.DataFrame):
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {"NPP": "#3498db", "Sine": "#9b59b6", "Ours": "#e74c3c"}
    for ax, ds in zip(axes, ["HEFMI_Healthy", "Shin"]):
        ax2 = ax.twinx()
        sub = df_amp[(df_amp["dataset"] == ds) & (df_amp["model"] == "EEGNet_Fusion")]
        for att in ["NPP", "Sine", "Ours"]:
            s = sub[sub["attack"] == att].sort_values("train_amp")
            ax.plot(s["train_amp"], s["asr"], marker="o", lw=2, color=colors[att], label=f"{att} ASR")
            ax2.plot(s["train_amp"], s["snr_db"], marker="^", lw=1.2, ls=":", color=colors[att], alpha=0.8)
        ax.set_title(ds.replace("_", " ") + " (EEGNet-Fusion)")
        ax.set_xlabel("Trigger Amplitude Multiplier (× baseline)")
        ax.set_ylabel("ASR (%)")
        ax2.set_ylabel("Signal SNR (dB)")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("RQ3: Trade-off Between Attack Success Rate (solid) and Signal SNR (dotted)", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig6_rq3_amplitude.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    df_pr, df_amp, df_cp = run_rq3()
    df_def = run_rq5()
    plot_fig5(df_pr)
    plot_fig6(df_amp)
    print(f"Batch 2 completed in {time.time() - t0:.1f}s")
