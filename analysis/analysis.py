"""Read-only analysis of the Version 4 study (one dataset per call).
Usage: python analysis.py <run_root> <out_dir>
Implements every test fixed in prereg.json, then the exploratory checks."""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy import stats

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
PRE = json.load(open(os.path.join(ROOT, "prereg.json")))
DATASET = PRE["dataset"]
PM = PRE["primary"]["primary_method"]
BB = {"R": "ResNet50", "D": "DenseNet121", "C": "ConvNeXt-Tiny"}
METHODS = ["gradcam", "gradcam_signed", "gradcampp", "layercam"]

rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "*", "result.json"))):
    if "/randlabel_" in p: continue
    r = json.load(open(p))
    assert r["fingerprint"] == PRE["fingerprint"] and not r["quick_run"]
    rows.append(r)
R = pd.DataFrame(rows)
for m in ["del", "ins", "stab_S0", "stab_S1", "stab_S2", "invalid", "del_beats_random", "ins_beats_random"]:
    R[f"primary_{m}"] = [r[f"expl_{PM[r.key]}_{m}"] for _, r in R.iterrows()]
R["primary_del_gap"] = R.expl_random_del - R.primary_del          # higher = better than random order
R["primary_ins_gap"] = R.primary_ins - R.expl_random_ins
print(f"{DATASET}: {len(R)} runs |", R.groupby("setting").size().to_dict())

PRIMARY_METRICS = [("test_acc", +1), ("test_f1", +1), ("test_ece", -1), ("primary_del", -1), ("primary_ins", +1), ("primary_stab_S1", +1)]
NAMES = {"test_acc": "Accuracy", "test_f1": "Macro-F1", "test_ece": "ECE", "primary_del": "Deletion AUC", "primary_ins": "Insertion AUC",
         "primary_stab_S1": "Stability (S1)", "test_last_acc": "Accuracy (last epoch)", "test_last_f1": "Macro-F1 (last epoch)",
         "test_last_ece": "ECE (last epoch)", "primary_stab_S0": "Stability (S0)", "primary_stab_S2": "Stability (S2)",
         "primary_del_gap": "Deletion gap to random", "primary_ins_gap": "Insertion gap to random"}

def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = np.isfinite(p); q = p[ok]
    order = np.argsort(q); m = len(q); adj = np.empty(m); run = 0.0
    for r_, i in enumerate(order): run = max(run, min(1.0, (m - r_) * q[i])); adj[i] = run
    out[ok] = adj; return out

def paired(a_set, b_set, key, metric, sign):
    a = R[(R.key == key) & (R.setting == a_set)].set_index("seed")[metric]
    b = R[(R.key == key) & (R.setting == b_set)].set_index("seed")[metric]
    s = sorted(set(a.index) & set(b.index)); d = (a.loc[s] - b.loc[s]).values.astype(float)
    n = len(d); md = d.mean(); sd = d.std(ddof=1) if n > 1 else np.nan
    if n > 1 and sd > 0:
        t = stats.ttest_1samp(d, 0); p = float(t.pvalue); h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n); dz = md / sd
    else:
        p, h, dz = np.nan, np.nan, np.nan
    return dict(backbone=BB[key], contrast=f"{a_set} - {b_set}", metric=NAMES.get(metric, metric), n=n,
                mean_a=a.loc[s].mean(), mean_b=b.loc[s].mean(), diff=md, ci_low=md - h, ci_high=md + h, d_z=dz, p=p,
                better_in=int(np.sum(sign * d > 0)), worse_in=int(np.sum(sign * d < 0)))

def family(name, contrasts, metrics, keys=("R", "D", "C")):
    out = []
    for a_set, b_set in contrasts:
        for k in keys:
            if not ((R.key == k) & (R.setting == a_set)).any() or not ((R.key == k) & (R.setting == b_set)).any(): continue
            for met, sg in metrics: out.append(paired(a_set, b_set, k, met, sg))
    T = pd.DataFrame(out); T["p_holm"] = holm(T.p); T.insert(0, "family", name)
    T["verdict"] = np.where(T.p_holm < 0.05, "significant (Holm)", np.where(T.p < 0.05, "raw p<0.05 only, inconclusive", "no evidence"))
    return T

FAM = {}
FAM["primary"] = family("primary: learnable - baseline", [("learnable", "baseline")], PRIMARY_METRICS)
FAM["learning_vs_fixed"] = family("learnable - fixed_start", [("learnable", "fixed_start")], PRIMARY_METRICS)
FAM["swap_cost"] = family("fixed_start - baseline", [("fixed_start", "baseline")], PRIMARY_METRICS)
FAM["smoothing"] = family("fixed_smooth - baseline", [("fixed_smooth", "baseline")], PRIMARY_METRICS)
FAM["start_value"] = family("learnable_hi vs baseline / learnable", [("learnable_hi", "baseline"), ("learnable_hi", "learnable")], PRIMARY_METRICS, keys=("R", "D"))
FAM["last_epoch"] = family("last epoch: learnable - baseline", [("learnable", "baseline")], [("test_last_acc", 1), ("test_last_f1", 1), ("test_last_ece", -1)])
om = []
for m in METHODS:
    for k in ("R", "D", "C"):
        for met, sg, lab in ((f"expl_{m}_del", -1, "del"), (f"expl_{m}_ins", 1, "ins"), (f"expl_{m}_stab_S1", 1, "stab S1")):
            x = paired("learnable", "baseline", k, met, sg); x["metric"] = f"{m} {lab}"; om.append(x)
T = pd.DataFrame(om); T["p_holm"] = holm(T.p); T.insert(0, "family", "other methods: learnable - baseline")
T["verdict"] = np.where(T.p_holm < 0.05, "significant (Holm)", np.where(T.p < 0.05, "raw p<0.05 only, inconclusive", "no evidence"))
FAM["other_methods"] = T
ALL = pd.concat(FAM.values(), ignore_index=True)
ALL.to_csv(os.path.join(OUT, "tests_all_families.csv"), index=False)

# stability variants (reported, not tested)
SV = R.groupby(["backbone", "setting"])[["primary_stab_S0", "primary_stab_S1", "primary_stab_S2"]].mean().round(4)
SV.to_csv(os.path.join(OUT, "stability_variants.csv"))

# metric validity (pre-registered rule)
mv = []
for k in BB:
    b = R[(R.key == k) & (R.setting == "baseline")]
    for lab, col in (("deletion", "primary_del_beats_random"), ("insertion", "primary_ins_beats_random")):
        n_ok = int((b[col] > 0.60).sum())
        mv.append(dict(backbone=BB[k], method=PM[k], metric=lab, share_beating_random_mean=b[col].mean(),
                       seeds_above_60pct=f"{n_ok}/{len(b)}", informative=n_ok >= 4))
MV = pd.DataFrame(mv); MV.to_csv(os.path.join(OUT, "metric_validity.csv"), index=False)

# sanity checks
RL = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(ROOT, "randlabel_*", "result.json"))])
casc = []
for _, rl in RL.iterrows():
    fin = R[(R.key == rl.key) & (R.setting == rl.setting) & (R.seed == 42)].sanity_final_ssim.values[0]
    casc.append(dict(backbone=rl.backbone, setting=rl.setting, cascading_final_ssim=fin, cross_seed_ref_ssim=rl.ssim_ref_vs_true,
                     cascading_passed=fin < rl.ssim_ref_vs_true, memorisation=rl.memorisation_acc, labelrand_ssim=rl.ssim_random_vs_true,
                     labelrand_p=rl.p_wilcoxon_less, labelrand_passed=rl.passed))
SAN = pd.DataFrame(casc).sort_values(["backbone", "setting"]); SAN.to_csv(os.path.join(OUT, "sanity_checks.csv"), index=False)

# descriptive table per setting
DESC = R.groupby(["backbone", "setting"]).agg(
    n=("seed", "size"), acc=("test_acc", "mean"), acc_sd=("test_acc", "std"), f1=("test_f1", "mean"), ece=("test_ece", "mean"),
    deletion=("primary_del", "mean"), insertion=("primary_ins", "mean"), stability_S1=("primary_stab_S1", "mean"),
    empty_maps=("primary_invalid", "mean"), random_del=("expl_random_del", "mean"), del_gap=("primary_del_gap", "mean"),
    ins_gap=("primary_ins_gap", "mean"), act_active=("expl_act_frac_active", "mean"), cam_positive=("expl_gradcam_frac_positive", "mean"),
    best_epoch=("best_epoch", "mean"), minutes=("wall_min", "mean")).round(4)
DESC.to_csv(os.path.join(OUT, "descriptive_by_setting.csv"))

# beta profiles: geometric mean of final betas, overall and by stage
def stage_of(key, name):
    if key == "R":
        if ".layer" not in name: return "stem"
        return "stage" + name.split(".layer")[1][0]
    if key == "D":
        for i in (1, 2, 3, 4):
            if f"denseblock{i}" in name or f"transition{i}" in name: return f"stage{i}"
        return "stage4" if name.endswith(".act") else "stem"
    idx = int(name.split("features.")[1].split(".")[0])
    return {1: "stage1", 3: "stage2", 5: "stage3", 7: "stage4"}.get(idx, "other")
bp = []
for _, r in R[R.setting.isin(["learnable", "learnable_hi"])].iterrows():
    start = 80.0 if r.setting == "learnable_hi" else (1.702 if r.key == "C" else 20.0)
    for nm, b in zip(r.beta_names, r.beta_best):
        bp.append(dict(backbone=r.backbone, setting=r.setting, seed=r.seed, stage=stage_of(r.key, nm), beta=b, start=start))
BP = pd.DataFrame(bp)
BPS = BP.groupby(["backbone", "setting", "stage"]).agg(geo_mean_beta=("beta", lambda x: float(np.exp(np.log(x).mean()))),
                                                         start=("start", "first"), share_sharper=("beta", lambda x: np.nan)).reset_index()
BPS["share_sharper"] = [float((BP[(BP.backbone == r.backbone) & (BP.setting == r.setting) & (BP.stage == r.stage)].beta > r.start).mean())
                        for _, r in BPS.iterrows()]
BPS.round(3).to_csv(os.path.join(OUT, "beta_profiles.csv"), index=False)

# exploratory: is the fixed_smooth gain present in every CAM method, and relative to random order?
ex = []
for k in BB:
    for m in METHODS:
        for col, sg, lab in ((f"expl_{m}_stab_S1", 1, "stability S1"), (f"expl_{m}_del", -1, "deletion")):
            x = paired("fixed_smooth", "baseline", k, col, sg); x["metric"] = f"{m} {lab}"; ex.append(x)
    for col, sg in (("primary_del_gap", 1), ("primary_ins_gap", 1), ("expl_random_del", -1)):
        ex.append(paired("fixed_smooth", "baseline", k, col, sg))
EX = pd.DataFrame(ex); EX["p_holm"] = np.nan; EX["verdict"] = "exploratory"; EX.to_csv(os.path.join(OUT, "exploratory_smoothing_by_method.csv"), index=False)

# image-level: empty maps and activation statistics by setting (pooled over seeds)
img = []
for p in glob.glob(os.path.join(ROOT, "[RDC]_*_s*", "explanations.csv")):
    k, st, s = os.path.basename(os.path.dirname(p)).split("_s")[0].split("_", 1)[0], os.path.basename(os.path.dirname(p)).rsplit("_s", 1)[0].split("_", 1)[1], int(p.split("_s")[-1].split("/")[0])
    e = pd.read_csv(p); e["key"], e["setting"], e["seed"] = k, st, s; img.append(e)
IMG = pd.concat(img, ignore_index=True)
IMG["primary_invalid"] = [r[f"{PM[r.key]}_invalid"] for _, r in IMG[["key", "gradcam_invalid", "layercam_invalid"]].iterrows()]
MECH = IMG.groupby(["key", "setting"]).agg(images=("test_index", "size"), empty_primary=("primary_invalid", "mean"),
                                            empty_gradcam=("gradcam_invalid", "mean"), empty_signed=("gradcam_signed_invalid", "mean"),
                                            act_active=("act_frac_active", "mean"), act_negative=("act_frac_negative", "mean"),
                                            gradcam_positive=("gradcam_frac_positive", "mean")).round(4).reset_index()
MECH["backbone"] = MECH.key.map(BB); MECH.drop(columns="key").to_csv(os.path.join(OUT, "mechanism_empty_maps.csv"), index=False)
# do empty maps go with wrong predictions?
EMPTY = IMG[IMG.key == "D"].groupby(["setting", "gradcam_invalid"]).agg(images=("correct", "size"), accuracy=("correct", "mean"), mean_confidence=("p_pred", "mean")).round(3)
EMPTY.to_csv(os.path.join(OUT, "densenet_empty_vs_correct.csv"))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
show = ["backbone", "contrast", "metric", "n", "mean_a", "mean_b", "diff", "ci_low", "ci_high", "d_z", "p", "p_holm", "better_in", "worse_in", "verdict"]
for k, T in FAM.items():
    print(f"\n==== {k} ====")
    print(T[show].round(4).to_string(index=False))
print("\n==== descriptive ===="); print(DESC.to_string())
print("\n==== stability variants ===="); print(SV.to_string())
print("\n==== metric validity ===="); print(MV.round(3).to_string(index=False))
print("\n==== sanity ===="); print(SAN.round(4).to_string(index=False))
print("\n==== beta profiles ===="); print(BPS.round(3).to_string(index=False))
print("\n==== exploratory smoothing by method ===="); print(EX[show].round(4).to_string(index=False))
print("\n==== mechanism ===="); print(MECH.to_string(index=False))
print("\n==== DenseNet: accuracy of images with empty (1) vs valid (0) Grad-CAM ===="); print(EMPTY.to_string())
R.to_pickle(os.path.join(OUT, "runs.pkl")); IMG.to_pickle(os.path.join(OUT, "images.pkl"))
