"""Read-only audit of the existing aggregate table. No model fitting or trial generation.
Reproduction environment: Python 3.12, pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1.
Usage: python scripts/audit_paired.py [results_directory] [--output FILE]
"""
from pathlib import Path
import argparse
import os
import hashlib
import pandas as pd
import numpy as np
import scipy
from scipy.stats import wilcoxon, binomtest

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Verify the 40 paired contrasts in Appendix A.")
parser.add_argument("results_dir", type=Path, nargs="?", default=ROOT / "results")
parser.add_argument("--output", type=Path, default=Path(os.environ.get(
    "CMIFUZZ_OUT_DIR", ROOT / "results")) / "paired_audit.csv")
args = parser.parse_args()
root = args.results_dir
path = root / "rq1_main_comparison.csv"
# The archived SHA-256 was computed on a Windows checkout. Normalize only line endings.
archived = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
if hashlib.sha256(archived).hexdigest() != "030559719cc63fa04e2dd54a88c657d94ed65b618f033913cfe912212d37f834":
    raise ValueError("Input differs from the archived benchmark after newline normalization.")
a = pd.read_csv(path)
b = pd.read_csv(root / 'rq1_paired_stats.csv').set_index(['dataset', 'comparison'])
key = ['dataset','subject','model','seed','attack']
assert len(a) == 5775 and not a.duplicated(key).any()
assert a.groupby(key[:-1]).attack.nunique().eq(7).all()
assert len(a.query("attack == 'Ours'")) == 825
assert (a.excess - (a.e1 - a.e0 - a.r1 + a.r0)).abs().max() < .0011
print("Versions", pd.__version__, np.__version__, scipy.__version__)

def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ascending = p[order] * np.arange(len(p),0,-1)
    out = np.zeros_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(ascending))
    return out

# Preserve the original grouping and summation order for the Wilcoxon audit.
sd = a.groupby(['dataset','model','attack','subject'], as_index=False)[['bca','asr','excess']].mean()
results = []
for ds in sd.dataset.unique():
    t = sd[sd.dataset == ds].groupby(['attack','subject'], as_index=False)[['bca','asr','excess']].mean()
    t = t.set_index(['attack','subject'])
    ours = a[(a.dataset == ds) & (a.attack == 'Ours')]
    cells = ours[['r0','r1','e0','e1']]
    boundary = cells.isin([0,100]).any(axis=1)
    print(ds, "seed labels", sorted(ours.seed.unique().tolist()), "any boundary", int(boundary.sum()), "/", len(cells))
    for k in ['excess','asr']:
        means = sd[(sd.dataset==ds) & (sd.attack!='Clean')].groupby(['model','attack'])[k].mean().unstack()
        print(ds, k, 'strict wins', int((means.Ours > means.drop(columns='Ours').max(axis=1)).sum()))
    for base in ['NPP','Sine','Sawtooth','Chirp','Blended']:
        for k in ['excess','asr']:
            lft, rgt = t.loc['Ours',k].sort_index(), t.loc[base,k].sort_index()
            assert lft.index.equals(rgt.index)
            x = (lft - rgt).to_numpy()
            n = len(x)
            leave_out = (x.sum()-x)/(n-1)
            ix = np.random.default_rng(42).integers(0,n,size=(2000,n))
            q1,q2 = np.percentile(x[ix].mean(axis=1),[2.5,97.5])
            prior = b.loc[ds,'Ours_vs_'+base]
            assert abs(x.mean() - prior['diff_'+k+'_pp']) <= .00501
            assert max(abs(q1 - prior[k+'_ci_low']),abs(q2 - prior[k+'_ci_high'])) <= .00501
            per_seed = a[(a.dataset==ds)&(a.attack.isin(['Ours',base]))].groupby(['seed','attack'])[k].mean().unstack()
            seed_diffs = per_seed.Ours-per_seed[base]
            # The sign test concerns direction among nonzero participant differences.
            # Rounding below only checks sensitivity to numerical ties.
            z = np.round(x,8)
            nz = int((z!=0).sum())
            results.append(dict(cohort=ds,role='exploratory' if ds=='SEFMEID' else 'main',
                comparator=base,endpoint='Delta_D' if k=='excess' else 'Delta_ASR',
                n=n,n_positive=int((x>0).sum()),n_zero_rounded=n-nz,mean_pp=x.mean(),
                ci_low_pp=q1,ci_high_pp=q2,omit_one_min_pp=leave_out.min(),omit_one_max_pp=leave_out.max(),
                **{'seed_'+str(i)+'_pp':seed_diffs.get(i,np.nan) for i in (42,43,44)},
                archived_Holm=prior['p_'+k+'_holm'],wilcoxon_p=wilcoxon(x,alternative='two-sided',method='auto').pvalue,
                rounded_p=wilcoxon(z,alternative='two-sided',method='auto').pvalue,
                sign_p=binomtest(int((z>0).sum()),nz).pvalue if nz else 1.0))
res = pd.DataFrame(results)
assert (res.groupby('endpoint').size() == 20).all()
for col in ['wilcoxon_p','rounded_p','sign_p']:
    res[col+'_Holm20'] = res.groupby('endpoint')[col].transform(holm)
assert (res.wilcoxon_p_Holm20.round(5) == res.archived_Holm).all(), 'Check versions, summation order and ties'
print('40 archived means, intervals and Holm values reproduced at displayed precision')
print(res[(res.comparator=='NPP') & (res.endpoint=='Delta_D')].to_string(index=False))
out = args.output
out.parent.mkdir(parents=True, exist_ok=True)
content = res.to_csv(index=False, float_format="%.10g", lineterminator="\n").encode("utf-8-sig")
if out.exists():
    if out.read_bytes() != content:
        raise FileExistsError(f"{out} has different contents. Select a new file with --output.")
else:
    out.write_bytes(content)
