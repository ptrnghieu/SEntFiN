"""Architecture figure of the RoBERTa multi-task triplet model (ACL paper style).

    python scripts/figures/multitask_architecture.py   # -> reports/figures/multitask_architecture.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})

INK = "#333333"
C = {"enc": "#dce8f5", "enc_e": "#5b7fa8", "tag": "#fbe3cf", "tag_e": "#c07a3d", "span": "#dff0e3",
     "span_e": "#5c9468", "head": "#ece3f3", "head_e": "#8166a0", "tok": "#f7f7f7", "out": "#ffffff"}

fig, ax = plt.subplots(figsize=(6.3, 3.75))
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")


def box(x, y, w, h, fc, ec, text="", fs=8, weight="normal", r=0.8, lw=0.8, color=INK, ls="-", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight, color=color, **kw)


def arrow(x1, y1, x2, y2, color=INK, lw=0.7, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=6, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- left: shared encoder + tagger
tokens = ["<s>", "Vingroup", "shares", "rose", "while", "VN-Index", "fell", "</s>"]
tags = ["", "B", "O", "O", "O", "B", "O", ""]
x0, tw, gap = 1.5, 6.4, 0.75
xs = [x0 + k * (tw + gap) for k in range(len(tokens))]
right = xs[-1] + tw
target_cols = {1: C["tag_e"], 5: C["tag_e"]}

for k, (x, t) in enumerate(zip(xs, tokens)):
    box(x, 1.0, tw, 3.6, C["tok"], "#9a9a9a", t, fs=5.5 if len(t) > 6 else 7, lw=0.6, r=0.6)
    arrow(x + tw / 2, 4.6, x + tw / 2, 6.6, lw=0.5)
box(x0, 6.6, right - x0, 6.0, C["enc"], C["enc_e"], "", lw=0.9)
ax.text((x0 + right) / 2, 10.3, "RoBERTa-base encoder (shared)", ha="center", va="center", fontsize=8.5,
        fontweight="bold", color=INK)
ax.text((x0 + right) / 2, 8.1, "12 layers, $d=768$, cased BPE", ha="center", va="center", fontsize=6.8,
        color="#555555")
for k, x in enumerate(xs):
    arrow(x + tw / 2, 12.6, x + tw / 2, 14.4, lw=0.5)
    box(x + 0.9, 14.4, tw - 1.8, 3.0, "#ffffff", C["enc_e"], f"$\\mathbf{{h}}_{{{k}}}$", fs=7.5, lw=0.6, r=0.5)
    arrow(x + tw / 2, 17.4, x + tw / 2, 19.4, lw=0.5)
box(x0, 19.4, right - x0, 4.6, C["tag"], C["tag_e"], "", lw=0.9)
ax.text((x0 + right) / 2, 21.7, "Linear $768\\!\\to\\!3$  +  CRF  (Viterbi)", ha="center", va="center", fontsize=8,
        fontweight="bold", color=INK)
for k, (x, t) in enumerate(zip(xs, tags)):
    if not t:
        continue
    arrow(x + tw / 2, 24.0, x + tw / 2, 25.8, lw=0.5)
    hit = k in target_cols
    box(x + 1.4, 25.8, tw - 2.8, 3.0, "#ffffff", C["tag_e"] if hit else "#9a9a9a", t, fs=7.5,
        weight="bold" if hit else "normal", lw=0.9 if hit else 0.5, r=0.5)
for y, label in ((27.3, "tags"), (33.8, "spans")):  # labels in the empty <s> column
    ax.text(xs[0] + tw / 2, y, label, ha="center", va="center", fontsize=6.6, style="italic", color="#555555")

# spans chosen by the CRF
for k, name in [(1, "Vingroup"), (5, "VN-Index")]:
    x = xs[k]
    box(x - 0.2, 32.2, tw + 0.4, 3.2, "#fff6ee", C["tag_e"], name, fs=5.7, lw=0.8, r=0.5)
    arrow(x + tw / 2, 28.8, x + tw / 2, 32.2, lw=0.6, color=C["tag_e"])

# ---------------------------------------------------------------- right: span heads
sx, sw = 62.5, 36.0
sy0, sy1 = 16.0, 39.0
box(sx, sy0, sw, sy1 - sy0, C["span"], C["span_e"], "", lw=0.9)
ax.text(sx + sw / 2, sy1 - 2.0, "Span representation (each span $i..j$)", ha="center", va="center", fontsize=7.6,
        fontweight="bold", color=INK)
lines = [
    "$\\mathbf{s}=\\tanh\\left(W_s[\\mathbf{h}_i;\\,\\mathbf{h}_j;\\,\\overline{\\mathbf{h}}_{i:j};\\,\\mathbf{w}_{j-i}]\\right)$",
    "$\\alpha_t=\\mathrm{softmax}_t\\left((W_q\\mathbf{s})^{\\top}\\mathbf{h}_t\\right)$",
    "$\\mathbf{c}=\\sum_t\\,\\alpha_t\\,\\mathbf{h}_t$",
    "$\\mathbf{r}=[\\mathbf{s};\\,\\mathbf{c}]\\in\\mathbb{R}^{1536}$",
]
for y, l in zip((32.6, 28.9, 25.4, 22.1), lines):
    ax.text(sx + sw / 2, y, l, ha="center", va="center", fontsize=8.2, color=INK)
ax.text(sx + sw / 2, 18.4, "first / last / mean token states, width embedding,\nattention from the span to the sentence",
        ha="center", va="center", fontsize=6.2, color="#4d6b55", linespacing=1.15)

# H feeds the span module (dashed)
arrow(right + 0.3, 15.9, sx, 20.0, color=C["enc_e"], lw=0.7, ls="--", rad=-0.12)
ax.text(57.6, 14.6, "$\\mathbf{H}$", fontsize=8, color=C["enc_e"])
# both spans feed it: bracket over the two span boxes
cx = [xs[1] + tw / 2, xs[5] + tw / 2]
by = 37.6
for c in cx:
    ax.plot([c, c], [35.4, by], color=C["tag_e"], lw=0.7)
ax.plot([cx[0], 59.5], [by, by], color=C["tag_e"], lw=0.7)
arrow(59.5, by, sx, 33.0, color=C["tag_e"], lw=0.7)
ax.text((cx[0] + cx[1]) / 2, by + 1.0, "predicted spans", ha="center", fontsize=6.5, color=C["tag_e"], style="italic")

# heads
hy, hw = 42.0, 17.0
box(sx, hy, hw, 4.6, C["head"], C["head_e"], "", lw=0.9)
ax.text(sx + hw / 2, hy + 3.0, "Sentiment head", ha="center", va="center", fontsize=7.4, fontweight="bold")
ax.text(sx + hw / 2, hy + 1.2, "Linear $1536\\!\\to\\!3$", ha="center", va="center", fontsize=6.6, color="#555555")
box(sx + sw - hw, hy, hw, 4.6, C["head"], C["head_e"], "", lw=0.9)
ax.text(sx + sw - hw / 2, hy + 3.0, "Aspect head", ha="center", va="center", fontsize=7.4, fontweight="bold")
ax.text(sx + sw - hw / 2, hy + 1.2, "Linear $1536\\!\\to\\!21$", ha="center", va="center", fontsize=6.6,
        color="#555555")
arrow(sx + hw / 2, sy1, sx + hw / 2, hy, lw=0.7)
arrow(sx + sw - hw / 2, sy1, sx + sw - hw / 2, hy, lw=0.7)
ax.text(sx + sw / 2, (sy1 + hy) / 2, "$\\mathbf{r}$", ha="center", va="center", fontsize=8.5)

# outputs
oy0, oy1 = 50.0, 57.6
box(sx, oy0, sw, oy1 - oy0, C["out"], "#888888", "", lw=0.7, ls="--")
ax.text(sx + sw / 2, oy1 - 1.8, "Output: (target, aspect, sentiment)", ha="center", va="center", fontsize=7.2,
        fontweight="bold")
ax.text(sx + sw / 2, oy0 + 2.4,
        "(Vingroup, Stock/Price Movement, positive)\n(VN-Index, Market/Equity Market, negative)",
        ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.25)
arrow(sx + hw / 2, hy + 4.6, sx + hw / 2, oy0, lw=0.6)
arrow(sx + sw - hw / 2, hy + 4.6, sx + sw - hw / 2, oy0, lw=0.6)

# ---------------------------------------------------------------- loss
ax.text(1.5, 55.6, "Training objective", fontsize=7.4, fontweight="bold", color=INK, ha="left")
ax.text(1.5, 51.4, "$\\mathcal{L}=\\mathcal{L}_{\\mathrm{CRF}}+\\lambda_s\\,\\mathcal{L}_{\\mathrm{sent}}"
                   "+\\lambda_a\\,\\mathcal{L}_{\\mathrm{asp}}$", fontsize=8.6, color=INK, ha="left")
ax.text(1.5, 47.2, "soft-label CE for sentiment, CE for aspect, $\\lambda_s=\\lambda_a=1$;\n"
                   "heads trained on gold spans, applied to CRF spans at inference",
        fontsize=6.2, color="#555555", ha="left", va="center", linespacing=1.15)

out = Path(__file__).resolve().parents[2] / "reports" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "multitask_architecture.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out / "multitask_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(out / "multitask_architecture.pdf")
