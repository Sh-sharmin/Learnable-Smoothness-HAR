import pandas as pd, numpy as np, sys
H = pd.read_csv("analysis_outputs/HAR/tests_all_families.csv"); S = pd.read_csv("analysis_outputs/S40/tests_all_families.csv")
k = ["family", "backbone", "contrast", "metric"]
M = H.merge(S, on=k, suffixes=("_har", "_s40"))
def strong(r, d):  # direction consistent in >= 4 of 5 seeds
    n = r[f"n_{d}"]; return max(r[f"better_in_{d}"], r[f"worse_in_{d}"]) >= 4
rows = []
for _, r in M.iterrows():
    same = np.sign(r.diff_har) == np.sign(r.diff_s40) and r.diff_har != 0
    both_holm = r.p_holm_har < 0.05 and r.p_holm_s40 < 0.05
    both_dir = strong(r, "har") and strong(r, "s40") and np.sign(r.better_in_har - r.worse_in_har) == np.sign(r.better_in_s40 - r.worse_in_s40)
    any_sig = r.p_holm_har < 0.05 or r.p_holm_s40 < 0.05
    rows.append(dict(**{c: r[c] for c in k}, diff_har=r.diff_har, p_holm_har=r.p_holm_har, diff_s40=r.diff_s40, p_holm_s40=r.p_holm_s40,
                     replicates=bool(same and (both_holm or both_dir)), both_holm=bool(same and both_holm), any_holm=bool(any_sig)))
O = pd.DataFrame(rows); O.to_csv("analysis_outputs/replication_har_s40.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(O[O.replicates | O.any_holm].round(4).to_string(index=False))
