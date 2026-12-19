import pandas as pd, numpy as np, glob, os, json
from scipy import stats
ROOTS = {"HAR": "results/HAR/530baf357f", "S40": "results/S40/270b36ca73"}
PM = {"R": "gradcam", "D": "gradcam", "C": "layercam"}; BB = {"R": "ResNet50", "D": "DenseNet121", "C": "ConvNeXt-Tiny"}
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); r = 0
    for i, k in enumerate(o): r = max(r, min(1, (m - i) * p[k])); adj[k] = r
    return adj
out = []
for ds, root in ROOTS.items():
    for k in BB:
        for s in (42, 7, 2024, 123, 3407):
            b = pd.read_csv(f"{root}/{k}_baseline_s{s}/explanations.csv").set_index("test_index")
            l = pd.read_csv(f"{root}/{k}_learnable_s{s}/explanations.csv").set_index("test_index")
            m = PM[k]; shared = (b[f"{m}_invalid"] == 0) & (l[f"{m}_invalid"] == 0)
            row = dict(ds=ds, k=k, seed=s, n_shared=int(shared.sum()), n=len(b))
            for met in ("del", "ins", "stab_ssim"):
                row[f"sh_{met}"] = l.loc[shared, f"{m}_{met}"].mean() - b.loc[shared, f"{m}_{met}"].mean()
                row[f"sg_{met}"] = l[f"gradcam_signed_{met}"].mean() - b[f"gradcam_signed_{met}"].mean()
            row["sg_del_beats_rand_base"] = (b.gradcam_signed_del < b.random_del).mean(); row["sg_ins_beats_rand_base"] = (b.gradcam_signed_ins > b.random_ins).mean()
            row["S0"] = l[f"{m}_stab_ssim"].mean() - b[f"{m}_stab_ssim"].mean()
            out.append(row)
D = pd.DataFrame(out)
res = []
for ds in ROOTS:
    for fam, cols in (("shared non-empty images", ["sh_del", "sh_ins", "sh_stab_ssim"]), ("signed Grad-CAM, all images", ["sg_del", "sg_ins", "sg_stab_ssim"]), ("S0 all maps", ["S0"])):
        rows = []
        for k in BB:
            for c in cols:
                d = D[(D.ds == ds) & (D.k == k)][c].values; t = stats.ttest_1samp(d, 0)
                h = stats.t.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
                rows.append(dict(ds=ds, family=fam, backbone=BB[k], metric=c, diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h, p=t.pvalue, pos=int((d > 0).sum())))
        T = pd.DataFrame(rows); T["p_holm"] = holm(T.p); res.append(T)
R = pd.concat(res); pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
print(D.groupby(["ds", "k"])[["n_shared", "n", "sg_del_beats_rand_base", "sg_ins_beats_rand_base"]].mean().round(3))
R.to_csv("analysis_outputs/sensitivity.csv", index=False)
# TOST on accuracy, margin +-1 point (post hoc)
print("\nTOST accuracy, margin 1 point")
for ds, an in (("HAR", "analysis_outputs/HAR"), ("S40", "analysis_outputs/S40")):
    T = pd.read_csv(f"{an}/tests_all_families.csv"); P = T[T.family.str.startswith("primary") & T.metric.isin(["Accuracy", "Macro-F1"])]
    for _, r in P.iterrows():
        sd = (r.ci_high - r["diff"]) / stats.t.ppf(.975, 4) * np.sqrt(5); se = sd / np.sqrt(5); d = r["diff"] * 100; se *= 100
        p_lo = stats.t.sf((d + 1) / se, 4); p_hi = stats.t.cdf((d - 1) / se, 4); h90 = stats.t.ppf(.95, 4) * se
        print(ds, r.backbone, r.metric, f"diff={d:+.2f} 90%CI=[{d-h90:+.2f},{d+h90:+.2f}] p_TOST={max(p_lo,p_hi):.4f}")
