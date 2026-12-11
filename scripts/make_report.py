import os
import json
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
root = os.environ.get("CMIFUZZ_OUT_DIR", os.path.join(REPO_ROOT, "results"))
expected_csv = [
    "rq1_main_comparison.csv",
    "rq2_stealth_preproc.csv",
    "rq3_poison_rate.csv",
    "rq3_amplitude.csv",
    "rq3_channel_phase.csv",
    "rq4_ablation_transfer.csv",
    "rq5_defense.csv",
    "rq6_efficiency.csv",
]
expected_figs = [
    "fig3_rq1_asr_comparison",
    "fig4_rq2_waveform_overlay",
    "fig5_rq3_poison_rate",
    "fig6_rq3_amplitude",
    "fig7_rq5_tsne",
    "fig8_rq6_efficiency",
]

lines = ["# IEEE TNSRE 补实验交付验收报告\n\n"]
with open(os.path.join(root, "env_info.json"), encoding="utf-8") as f:
    env = json.load(f)
lines.append(f"- **运行硬件**：{env['gpu']} | PyTorch `{env['pytorch']}` | Python `{env['python']}`\n")
lines.append(f"- **输出目录**：`{root}`\n\n")

lines.append("## 1. 文件清单核对表\n\n")
lines.append("| 类型 | 文件名 | 状态 | 规模 |\n| :--- | :--- | :---: | :--- |\n")
for fn in expected_csv:
    p = os.path.join(root, fn)
    ok = os.path.exists(p) and os.path.getsize(p) > 0
    rows = len(pd.read_csv(p)) if ok else 0
    lines.append(f"| CSV | `{fn}` | {'✅' if ok else '❌'} | {rows} 行 |\n")
for fg in expected_figs:
    p_pdf = os.path.join(root, "figures", fg + ".pdf")
    p_png = os.path.join(root, "figures", fg + ".png")
    ok = os.path.exists(p_pdf) and os.path.exists(p_png) and os.path.getsize(p_pdf) > 0
    kb = round(os.path.getsize(p_pdf) / 1024, 1) if ok else 0
    lines.append(f"| Figure | `figures/{fg}.pdf/.png` | {'✅' if ok else '❌'} | {kb} KB (PDF) |\n")

df1 = pd.read_csv(os.path.join(root, "rq1_main_comparison.csv"))
lines.append("\n## 2. RQ1 主对比实验均值汇总（跨 5 模型均值）\n\n")
g1 = df1.groupby(["dataset", "attack"])[["bca", "delta_bca", "asr", "excess", "snr_db", "pcc"]].mean().round(2)
lines.append(g1.to_markdown() + "\n")

df2 = pd.read_csv(os.path.join(root, "rq2_stealth_preproc.csv"))
lines.append("\n## 3. RQ2 复杂预处理抗性汇总（ASR %，跨数据集与模型均值）\n\n")
g2 = df2.pivot_table(index="attack", columns="preproc", values="asr", aggfunc="mean").round(2)
lines.append(g2.to_markdown() + "\n")

df5 = pd.read_csv(os.path.join(root, "rq5_defense.csv"))
lines.append("\n## 4. RQ5 防御对抗汇总（跨数据集与模型均值）\n\n")
g5 = df5.groupby(["attack", "defense", "defense_param"])[["bca", "asr", "delta_asr"]].mean().round(2)
lines.append(g5.to_markdown() + "\n")

df4 = pd.read_csv(os.path.join(root, "rq4_ablation_transfer.csv"))
lines.append("\n## 5. RQ4 消融、双向目标与跨人群迁移汇总\n\n")
lines.append(df4.to_markdown(index=False) + "\n")

df6 = pd.read_csv(os.path.join(root, "rq6_efficiency.csv"))
lines.append("\n## 6. RQ6 运行开销汇总（Shin，Ours）\n\n")
lines.append(df6[df6["attack"] == "Ours"].to_markdown(index=False) + "\n")

out_md = os.path.join(root, "DELIVERY_REPORT.md")
with open(out_md, "w", encoding="utf-8") as f:
    f.writelines(lines)

print("Generated:", out_md)
print("\n--- RQ2 Pivot (ASR %) ---")
print(g2)
print("\n--- RQ5 Defense (Attack x Defense) ---")
print(df5.groupby(["attack", "defense"])[["bca", "asr", "delta_asr"]].mean().round(2))
