"""Plot of test top-1 against board energy per image, one point per configuration of table_data.csv (this
folder) that has both a board energy and server seeds. The target region is shaded. Three groups: the ViT-B/16
baseline, the looped ViT with extended distillation (proposed), and every other row.
Bars: 95% CI over seeds (vertical) and session range (horizontal). Points below the y-range sit on the bottom
edge with their value written. Writes energy_accuracy.pdf and energy_accuracy.png in this folder."""
import csv, math, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {2: 12.706, 3: 4.303}
TARGET_E, FLOOR, YMIN, YMAX = 9.79, 95.5, 94.0, 97.0


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def group(r):
    if r["stage"] == "#":
        return None
    if r["model"].startswith("ViT-B/16 baseline"):
        return "ref"
    if r["model"].startswith("Looped ViT, extended"):
        return "ours"
    return "other"


STYLE = {"ref": ("#1f5fa8", "o", 4.5, "Baseline"),
         "other": ("#8a9096", "o", 4.5, "Other"),
         "ours": ("#1e8a4c", "o", 4.5, "Proposed (looped ViT)")}
# model -> (text, text x, text y) in data coordinates; a leader line joins text and point
LABEL = {"ViT-B/16 baseline (seeds 17, 0, 1)": ("ViT-B/16", 85, 96.42),
         "ViT-S/16, standard distillation": ("ViT-S/16", 24, 96.35),
         "ViT-Ti/16, standard distillation": ("ViT-Ti/16", 15.5, 96.05),
         "Looped ViT, extended distillation, 224 px": ("looped ViT, 224 px", 14.0, 96.62),
         "Looped ViT, extended dist., 176$\\rightarrow$224 px exit": ("looped ViT, 176$\\rightarrow$224 px", 5.15, 96.62),
         "Extended distillation, 176 px only": ("ViT-Ti/16, 176 px", 5.15, 95.62),
         "Recurrent loop $E$=4, $A$=10, standard dist.": ("loops, standard distillation", 12.5, 94.55),
         "Expert loop $K$=12 (no sharing)": ("expert loop", 38, 95.15),
         "ViT-Ti/16, token merging, 7 tokens per block": ("token merging", 17, 94.95)}

fig, ax = plt.subplots(figsize=(3.45, 2.85))
ax.axvspan(1, TARGET_E, ymin=(FLOOR - YMIN) / (YMAX - YMIN), ymax=1, color="#1e8a4c", alpha=0.10, lw=0, zorder=0)
ax.axvline(TARGET_E, color="#1e8a4c", lw=0.8, ls="--", zorder=1)
ax.axhline(FLOOR, color="#333333", lw=0.8, ls="--", zorder=1)
ax.text(5.15, 96.93, "target region: $\\leq$ 9.79 mJ and $\\geq$ 95.5%", fontsize=5.8, color="#1e8a4c", va="top")
ax.text(118, FLOOR + 0.03, "accuracy floor 95.5%", fontsize=5.5, ha="right", va="bottom", color="#333333")
handles = {}
for r in rows if False else list(csv.DictReader(open(os.path.join(HERE, "table_data.csv"),
                                                       encoding="utf-8"))):
    e = num(r["e_mean"])
    s = [v for v in (num(r[k]) for k in ("s0", "s1", "s2")) if v is not None]
    if e is None or not s:
        continue
    g = group(r)
    if g is None:
        continue
    color, mk, size, name = STYLE[g]
    m = statistics.mean(s)
    ci = T975[len(s)] * statistics.stdev(s) / math.sqrt(len(s)) if len(s) > 1 else 0.0
    if m < YMIN:
        ax.plot(e, YMIN, mk, color=color, ms=size, clip_on=False, zorder=4)
        ax.annotate(f"{m:.1f}%", (e, YMIN), xytext=(-22 if e < 9 else 4, 3), textcoords="offset points", fontsize=5, color=color)
        continue
    lo, hi = num(r["e_min"]), num(r["e_max"])
    xerr = [[e - lo], [hi - e]] if lo is not None else None
    h = ax.errorbar(e, m, yerr=ci, xerr=xerr, fmt=mk, color=color, ms=size, lw=0.6, capsize=1.2,
                    mec="white", mew=0.4, zorder=5 if g == "ours" else 3, alpha=1.0 if g != "other" else 0.85)
    handles.setdefault(g, h)
    key = r["model"]
    if key in LABEL:
        t, tx, ty = LABEL[key]
        ax.annotate(t, (e, m), xytext=(tx, ty), textcoords="data", fontsize=5.6, color="#222222",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888", shrinkA=1, shrinkB=3))
ax.set_xscale("log")
ax.set_xlim(5, 120)
ax.xaxis.set_major_locator(FixedLocator([5, 7, 10, 20, 50, 100]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["5", "7", "10", "20", "50", "100"])
ax.set_ylim(YMIN, YMAX)
ax.set_xlabel("Board energy per image (mJ), log scale; lower is better", fontsize=7)
ax.set_ylabel("Test top-1 (%), seed mean; higher is better", fontsize=7)
ax.tick_params(labelsize=6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(True, which="major", color="#ececec", lw=0.5, zorder=0)
order = ["ours", "ref", "other"]
fig.legend([handles[g] for g in order if g in handles], [STYLE[g][3] for g in order if g in handles],
           loc="upper center", ncol=3, fontsize=5.6, frameon=False, bbox_to_anchor=(0.55, 1.0), handletextpad=0.4)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(HERE, "energy_accuracy.pdf"))
fig.savefig(os.path.join(HERE, "energy_accuracy.png"), dpi=220)
print("wrote energy_accuracy.pdf/.png")
