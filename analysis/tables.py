import pandas as pd, numpy as np
T = {"HAR": pd.read_csv("analysis_outputs/HAR/tests_all_families.csv"), "S40": pd.read_csv("analysis_outputs/S40/tests_all_families.csv")}
BBS = [("ResNet50", "ResNet50"), ("DenseNet121", "DenseNet121"), ("ConvNeXt-Tiny", "ConvNeXt-T")]
def g(Tt, fam, b, met):
    q = Tt[(Tt.family == fam) & (Tt.backbone == b) & (Tt.metric == met)]; return q.iloc[0] if len(q) else None
def sgn(v, d=2): s = f"{v:+.{d}f}"; return s.replace("-", "$-$")
def pf(p): return "$<$.001" if p < 0.001 else (f"{p:.3f}"[1:] if p < 1 else "1")
rows = []
for ds, Tt in T.items():
    for i, (b, bn) in enumerate(BBS):
        P = "primary: learnable - baseline"
        a = g(Tt, P, b, "Accuracy"); f = g(Tt, P, b, "Macro-F1"); e = g(Tt, P, b, "ECE")
        dl = g(Tt, P, b, "Deletion AUC"); ins = g(Tt, P, b, "Insertion AUC"); st = g(Tt, P, b, "Stability (S1)")
        cells = [f"{100*a.mean_b:.2f}", f"{100*a.mean_a:.2f}",
                 f"{sgn(100*a['diff'])} [{sgn(100*a.ci_low)}, {sgn(100*a.ci_high)}]",
                 f"{sgn(100*f['diff'])} ({pf(f.p_holm)})", f"{sgn(100*e['diff'])} ({pf(e.p_holm)})",
                 f"{sgn(dl['diff'],3)} ({pf(dl.p_holm)})", f"{sgn(ins['diff'],3)} ({pf(ins.p_holm)})", f"{sgn(st['diff'],3)} ({pf(st.p_holm)})"]
        lead = f"\\multirow{{3}}{{*}}{{{'HAR' if ds=='HAR' else 'S40'}}}" if i == 0 else ""
        rows.append(f"{lead} & {bn} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule" if ds == "HAR" else "")
open("tab_primary.tex", "w").write("\n".join(rows))
# controls
fams = [("learnable - fixed_start", "learnable", "fixed_start"), ("fixed_smooth - baseline", "fixed_smooth", "baseline"),
        ("learnable_hi vs baseline / learnable", "learnable_hi", "baseline")]
rows = []
for ds, Tt in T.items():
    for i, (b, bn) in enumerate(BBS):
        cells = []
        for fam, a_, b_ in fams:
            for met, sc, d in (("Accuracy", 100, 2), ("Insertion AUC", 1, 3), ("Stability (S1)", 1, 3)):
                q = Tt[(Tt.family == fam) & (Tt.backbone == b) & (Tt.metric == met) & (Tt.contrast == f"{a_} - {b_}")]
                if not len(q): cells.append("--"); continue
                q = q.iloc[0]; v = sgn(sc * q["diff"], d)
                cells.append(f"\\textbf{{{v}}}" if q.p_holm < 0.05 else v)
        lead = f"\\multirow{{3}}{{*}}{{{'HAR' if ds=='HAR' else 'S40'}}}" if i == 0 else ""
        rows.append(f"{lead} & {bn} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule" if ds == "HAR" else "")
open("tab_controls.tex", "w").write("\n".join(rows))
print(open("tab_primary.tex").read()); print(open("tab_controls.tex").read())
