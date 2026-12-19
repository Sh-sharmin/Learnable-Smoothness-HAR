import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"], "font.size": 8,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
OUT = "figures/"
T = {"HAR": pd.read_csv("analysis_outputs/HAR/tests_all_families.csv"), "Stanford 40": pd.read_csv("analysis_outputs/S40/tests_all_families.csv")}
BB = ["ResNet50", "DenseNet121", "ConvNeXt-Tiny"]

# ---------- Fig. 1: framework ----------
fig, ax = plt.subplots(figsize=(3.45, 2.25)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#444", lw=0.6))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=6.6, weight="bold")
    ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=5.3, linespacing=1.3)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444"))
box(0.05, 2.95, 3.1, 2.55, "Data", "HAR (15 classes)\nStanford 40 (40 classes)\nde-duplication\nnew split per seed", "#e8f0fb")
box(3.45, 2.95, 3.1, 2.55, "Backbones, settings", "ResNet50, DenseNet121\nConvNeXt-Tiny\n5 activation settings\n5 paired seeds", "#e9f6ec")
box(6.85, 2.95, 3.1, 2.55, "Training", "3 stages, 38 epochs\nno early stopping\nbest-val checkpoint\nlast epoch also scored", "#fbeaf0")
box(6.85, 0.05, 3.1, 2.55, "Prediction", "accuracy\nmacro-F1\nECE (15 bins)", "#e8f0fb")
box(3.45, 0.05, 3.1, 2.55, "Explanations", "4 CAM methods\ndeletion, insertion\nvs random order\nstability, empty maps", "#e9f6ec")
box(0.05, 0.05, 3.1, 2.55, "Inference", "paired t, 95% CI\nHolm, 18 tests\nMDE, sanity checks\nreplication", "#fbeaf0")
arrow(3.15, 4.2, 3.45, 4.2); arrow(6.55, 4.2, 6.85, 4.2); arrow(8.4, 2.95, 8.4, 2.6)
arrow(6.85, 1.3, 6.55, 1.3); arrow(3.45, 1.3, 3.15, 1.3)
fig.savefig(OUT + "fig1_framework.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(fig)

# ---------- Fig. 2: forest plot ----------
contr = [("primary: learnable - baseline", "learnable$-$baseline", "#1f4e9c", "o"),
         ("learnable - fixed_start", "learnable$-$fixed_start", "#5a9b5a", "s"),
         ("fixed_smooth - baseline", "fixed_smooth$-$baseline", "#c0392b", "D")]
mets = [("Accuracy", 100, "$\\Delta$ accuracy (points)", (-6, 6)), ("Insertion AUC", 1, "$\\Delta$ insertion AUC", (-0.25, 0.25)),
        ("Stability (S1)", 1, "$\\Delta$ stability SSIM (S1)", (-0.12, 0.12))]
fig, axes = plt.subplots(2, 3, figsize=(7.1, 2.55), sharey=True)
for r, (ds, Tt) in enumerate(T.items()):
    for c, (met, sc, lab, xl) in enumerate(mets):
        ax = axes[r, c]; ax.axvline(0, color="#888", lw=0.6, ls="--")
        yt, yl = [], []
        for i, b in enumerate(BB):
            for j, (fam, nm, col, mk) in enumerate(contr):
                q = Tt[(Tt.family == fam) & (Tt.backbone == b) & (Tt.metric == met)]
                y = -(i * 4 + j)
                if len(q):
                    q = q.iloc[0]; d, lo, hi = q["diff"] * sc, q.ci_low * sc, q.ci_high * sc
                    filled = q.p_holm < 0.05
                    if d < xl[0]:
                        ax.annotate(f"{d:.1f}", (xl[0], y), xytext=(xl[0] + 0.28 * (xl[1] - xl[0]), y), fontsize=6, va="center", color=col,
                                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=col))
                    else:
                        ax.errorbar(d, y, xerr=[[d - max(lo, xl[0])], [min(hi, xl[1]) - d]], fmt=mk, ms=3.2, color=col, mfc=col if filled else "white",
                                    mew=0.8, elinewidth=0.8, capsize=1.5)
            yt.append(-(i * 4 + 1)); yl.append(b)
        ax.set_xlim(*xl); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(labelsize=7, length=2)
        if r == 1: ax.set_xlabel(lab, fontsize=7.5)
        if c == 0: ax.set_ylabel(ds, fontsize=8, weight="bold")
handles = [plt.Line2D([], [], marker=mk, color=col, ls="none", ms=4, label=nm) for _, nm, col, mk in contr]
handles.append(plt.Line2D([], [], marker="o", color="k", mfc="white", ls="none", ms=4, label="open: not Holm-significant"))
fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.8)
fig.savefig(OUT + "fig2_effects.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(fig)

# ---------- Fig. 3 and Fig. 4 (separate) ----------
sets = ["baseline", "learnable_hi", "learnable", "fixed_start", "fixed_smooth"]
lab = ["baseline", "learnable\n$\\beta_0$=80", "learnable\n$\\beta_0$=20", "fixed\n$\\beta$=20", "fixed\n$\\beta$=1"]
DS = (("HAR", "analysis_outputs/HAR", "#1f4e9c"), ("Stanford 40", "analysis_outputs/S40", "#e08a2e"))
fig, a1 = plt.subplots(figsize=(3.45, 2.15)); w = 0.38; x = np.arange(len(sets))
for k, (ds, an, col) in enumerate(DS):
    M = pd.read_csv(f"{an}/mechanism_empty_maps.csv"); M = M[M.backbone == "DenseNet121"].set_index("setting")
    v = [100 * M.loc[s_, "empty_gradcam"] for s_ in sets]
    b = a1.bar(x + (k - 0.5) * w, v, w, color=col, label=ds)
    for xi, vi in zip(x + (k - 0.5) * w, v): a1.text(xi, vi + 0.8, (f"{vi:.2f}" if 0 < vi < 0.1 else f"{vi:.1f}"), ha="center", va="bottom", fontsize=5.8)
a1.set_xticks(x); a1.set_xticklabels(lab, fontsize=7); a1.set_ylabel("Empty Grad-CAM maps (%)", fontsize=8)
a1.set_ylim(0, 58); a1.legend(fontsize=7, frameon=False, loc="upper left"); a1.tick_params(labelsize=7, length=2)
a1.text(0.02, 0.70, "Signed Grad-CAM: 0% in every setting", transform=a1.transAxes, fontsize=6.8, style="italic")
fig.tight_layout(); fig.savefig(OUT + "fig3_empty_maps.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(fig)

fig, a2 = plt.subplots(figsize=(3.45, 2.15)); xb = np.arange(3); w = 0.19
for k, (ds, an, col) in enumerate(DS):
    V = pd.read_csv(f"{an}/metric_validity.csv")
    for j, met in enumerate(("deletion", "insertion")):
        v = [100 * V[(V.backbone == bn) & (V.metric == met)].share_beating_random_mean.values[0] for bn in BB]
        off = (-1.5 + 2 * j + k) * w
        a2.bar(xb + off, v, w, color=col, alpha=0.45 if met == "deletion" else 1.0, hatch="///" if met == "deletion" else None,
               edgecolor=col, linewidth=0.5, label=f"{ds}, {met}")
a2.axhline(50, color="#555", lw=0.6, ls="--"); a2.axhline(60, color="#c0392b", lw=0.8, ls=":")
a2.text(2.55, 61.5, "60% rule", fontsize=6.3, color="#c0392b", ha="right"); a2.text(2.55, 45, "chance", fontsize=6.3, color="#555", ha="right")
a2.set_xticks(xb); a2.set_xticklabels(["ResNet50\n(Grad-CAM)", "DenseNet121\n(Grad-CAM)", "ConvNeXt-Tiny\n(LayerCAM)"], fontsize=7)
a2.set_ylim(0, 128); a2.set_yticks(range(0, 101, 20)); a2.set_ylabel("Images beating random order (%)", fontsize=8)
a2.legend(fontsize=6.2, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), columnspacing=0.8, handlelength=1.4)
a2.tick_params(labelsize=7, length=2)
fig.tight_layout(); fig.savefig(OUT + "fig4_metric_validity.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(fig)
print("ok")
