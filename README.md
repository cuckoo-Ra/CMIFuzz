# CMIFuzz: Paired Cross-Modal Backdoor Evaluation and Hemodynamic Optical Trigger Analysis for Hybrid EEG-fNIRS Motor Imagery BCIs

Official code and verified benchmark summary archive for the IEEE Transactions on Neural Systems and Rehabilitation Engineering (TNSRE) manuscript:

> **Paired Cross-Modal Backdoor Evaluation and Hemodynamic Optical Trigger Analysis for Hybrid EEG-fNIRS Motor Imagery BCIs**  
> Leixuan Zhang, Yang Bai, and Jinyin Chen\*  
> College of Computer Science and Technology (College of Software, College of Artificial Intelligence), Zhejiang University of Technology, Hangzhou 310023, China

<p align="center">
  <img src="docs/fig1_architecture.png" alt="Overview of CMIFuzz" width="96%"/>
</p>

## Overview

Single-modality electroencephalography (EEG) backdoor evaluations rely on raw target prediction rates (ASR) and sharp periodic pulse triggers. When transferred directly to hybrid EEG and functional near-infrared spectroscopy (fNIRS) motor imagery (MI) decoders, raw ASR conflates training-history drift with baseline class bias and normal optical sensitivity, while sharp impulses lose most of their energy under routine fNIRS low-pass smoothing and common average referencing (CAR).

**CMIFuzz** resolves both challenges through three coupled components:
1. **Hemodynamic-Matched Optical Trigger**: Synthesizes a smooth biphasic Gaussian envelope with random phase offset ($\phi \in [0, 0.8]$) and alternating near-zero channel polarity across 30% of optical features, preserving at least `72.8%` low-pass spectral energy (versus `93.75%` attenuation for sharp narrow period pulses) while resisting CAR.
2. **Four-Cell Paired Contrast Oracle**: Locks participant, session, trial key, instructed cue, and primary EEG recording across a clean reference decoder ($h=0$) and a 5%-poisoned experimental decoder ($h=1$), computing participant-level paired excess $D_{is} = 100(\Delta_1 - \Delta_0)$ that analytically cancels baseline class bias and ordinary optical sensitivity.
3. **Conditional Flip Accounting & 20-Step Replay**: Tracks conditional decision flips (`CFR`) strictly over initially correct left-hand trials alongside runtime selective-gating trade-offs during ordered 20-step assistive control episodes.

## Headline Empirical Findings

- **Deconfounded Paired Excess Across Four Cohorts**: Across five uncalibrated fusion architectures (`EEGNet-Fusion`, `DeepCNN-Fusion`, `Late Fusion`, `Transformer`, `MeanFeat-Ridge`) and four public cohorts, participant-level paired excess significantly outperforms adapted NPP by **+10.32 to +35.11 pp** (all Holm-corrected $p < 0.01$), including **+26.05 pp** (`95% CI [21.84, 30.21]`) on Shin (29 participants) and **+35.11 pp** on HEFMI Healthy.
- **Conditional Flip Rate (Shin EEGNet-Fusion)**: Flips **54.80%** of initially correct left-hand trials compared with **26.77%** under adapted NPP (`>2x`).
- **Session-Calibrated Transformer (Shin)**: Attains **68.22%** clean balanced accuracy with symmetric hand recalls (`67.36%` vs `69.08%`) while still incurring **17.01 pp** paired excess error (`27/29` participants positive).
- **Preprocessing & Defense Survival**: Retains **87.02%** ASR under three-tap moving-average smoothing and **96.43%** under demeaning plus smoothing (versus **46.45%** and **48.59%** for adapted NPP), and remains active after clean fine-tuning (**80.70%**) and 5-run Monte Carlo SAP (**70.14%–74.00%**).

## Repository Structure

```text
CMIFuzz/
├── docs/
│   └── fig1_architecture.png          # Overview schematic of CMIFuzz
├── plotting/
│   ├── draw_fig1_evomal_style.py      # Vector architecture diagram generator (PDF/SVG/PNG)
│   └── draw_publication_figures.py    # Multi-panel experimental figures generator (Figs. 2–6)
├── results/
│   ├── env_info.json                  # Reference workstation hardware/software metadata
│   ├── rq1_main_comparison.csv        # 5,775-row cross-cohort, cross-architecture benchmark
│   ├── rq1_paired_stats.csv           # Participant bootstrap 95% CIs and Holm Wilcoxon tests
│   ├── rq1_flip_rate_persubj.csv      # Participant-level conditional flip rates
│   ├── rq2_stealth_preproc.csv        # 96 preprocessing survival configurations + SNR/PCC
│   ├── rq3_poison_rate.csv            # Poisoning prevalence sweep (1%–10%)
│   ├── rq3_amplitude.csv              # Trigger gain vs feature SNR sweep
│   ├── rq3_channel_phase.csv          # Channel coverage & synchronized/random phase sweep
│   ├── rq3_amp_mismatch.csv           # 4x4 train-test amplitude mismatch matrices
│   ├── rq4_ablation_transfer.csv      # Single-factor ablations, reversal, patient transfer
│   ├── rq4_modality_ablation.csv      # EEG-only vs fNIRS-only vs Multimodal fusion checks
│   ├── rq5_defense.csv                # Clean fine-tuning and Gaussian smoothing survival
│   ├── rq5_true_stochastic_sap.csv    # 5-run Monte Carlo Stochastic Activation Pruning
│   ├── rq6_efficiency.csv             # Per-trial trigger, training, and inference timings
│   └── calibrated_gating/
│       ├── shin_calibrated_persubj.csv # Session-calibrated Shin 29-subject summary
│       ├── branch_counts.csv           # Fusion-boundary crossing decomposition
│       └── gate_pairs.csv              # 272 test-calibrator selective-gate pairs
├── scripts/
│   ├── run_batch1.py                  # Core RQ1/RQ2 benchmark (4 cohorts x 5 models x 6 triggers)
│   ├── run_batch2.py                  # RQ3 sensitivity sweeps & hyperparameter ablations
│   ├── run_batch3.py                  # RQ4 ablations/transfer, RQ5 defenses, RQ6 timings
│   ├── run_upgrade.py                 # Paired stats, Fisher check, mismatch, MC-SAP, CFR
│   ├── make_report.py                 # Summary report generator
│   └── p300_reproduce.py              # Upstream EPFL P300 EEGNet NPP reproduction check
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Environment Setup

Verified on Windows 11 with an NVIDIA GeForce RTX 4060 Laptop GPU (`Python 3.12.8`, `PyTorch 2.14.1+cu130`):

```bash
git clone https://github.com/cuckoo-Ra/CMIFuzz.git
cd CMIFuzz
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Public Datasets

Per dataset redistribution terms, raw EEG-fNIRS recordings are **not** bundled in this repository and must be obtained directly from their official public releases:

1. **Shin MI (29 participants)**: J. Shin et al., *"Open access dataset for EEG+NIRS single-trial classification,"* IEEE TNSRE, 2017. (`DOI: 10.1109/TNSRE.2016.2628057`)
2. **HEFMI-ICH (Healthy + 20 stroke patients)**: J. Shi et al., *"HEFMI-ICH: A hybrid EEG-fNIRS motor imagery dataset for brain-computer interface in intracerebral hemorrhage,"* Scientific Data, 2025. (`DOI: 10.1038/s41597-025-06100-7`)
3. **SEFMEID (10 native optical participants)**: X. Wu et al., *"A synchronous EEG-fNIRS motor execution and imagery dataset,"* Scientific Data, 2026. (`DOI: 10.1038/s41597-026-08298-6`)
4. **MIND (audited & excluded)**: L. Feng et al., Science Data Bank, 2026. (`DOI: 10.57760/sciencedb.34326`)

## Usage

### 1. Regenerate Publication Figures Directly from Included Summary CSVs

You can immediately regenerate `Fig. 1`, `Fig. 2`, `Fig. 3`, `Fig. 5`, and `Fig. 6` from the included `results/` CSVs without downloading raw neural datasets (note that `Fig. 4` additionally reads cached Shin trial waveforms when available):

```bash
python plotting/draw_fig1_evomal_style.py
python plotting/draw_publication_figures.py
```

Outputs are written to `figures/`.

### 2. Re-Run Neural Benchmarks from Cached Bimodal Feature Archives

Place your preprocessed `.npz` bimodal feature caches (`HEFMI_Normals_with_covs.npz`, `HEFMI_Patients_with_covs.npz`, `Shin_MI_with_covs.npz`, `SEFMEID_optical_timeseries_6s.npz`) in `data/cache/` (or set `CMIFUZZ_DATA_DIR`), then execute:

```bash
python scripts/run_batch1.py
python scripts/run_batch2.py
python scripts/run_batch3.py
python scripts/run_upgrade.py
```

To verify the upstream single-modality EEG P300 reproduction of Meng et al. (`61.75%` vs `61.83%` BCA), place the EPFL P300 data under `data/epfl/` and the upstream `NPP_Attack` baseline under `external/NPP_Attack/`, then run:

```bash
python scripts/p300_reproduce.py
```

## Citation

If you find CMIFuzz useful in your research, please cite:

```bibtex
@article{zhang2026cmifuzz,
  title   = {Paired Cross-Modal Backdoor Evaluation and Hemodynamic Optical Trigger Analysis for Hybrid EEG-fNIRS Motor Imagery BCIs},
  author  = {Zhang, Leixuan and Bai, Yang and Chen, Jinyin},
  journal = {IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
