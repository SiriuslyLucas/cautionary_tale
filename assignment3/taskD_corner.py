"""Assignment 3 - Task D: corner plot of the posterior of the JWST retrieval.

Reads assignment3_taskD_samples.txt (written by taskD_retrieval.py) and saves
assignment3_taskD_corner.png. Needs: pip install corner
Run from anywhere:  python assignment3/taskD_corner.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import corner

here = Path(__file__).resolve().parent
path = here / "assignment3_taskD_samples.txt"

hdr = open(path).readline().lstrip("#").split()[1:]
d = np.loadtxt(path)
w = d[:, 0] / d[:, 0].sum()
S = d[:, 1:]

labels = [r"$R_p$ ($R_\mathrm{J}$)", r"$T$ (K)", r"log H$_2$O", r"log CH$_4$", r"log CO$_2$", r"log CO"]
# published values (Madhusudhan et al. 2023); Rp from Rp/R* = 0.0538 scaled with our R* = 0.411 R_sun
rp_pub = 0.0538 * 0.411 * 695700 / 71492
truths = [rp_pub, 242.0, None, -1.74, -2.09, None]
upper = {2: -3.06, 5: -3.50}          # published 95% upper limits (H2O, CO)
RED = "#C0392B"


def wq(x, q):
    """Weighted quantile."""
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return np.interp(q, c, x[i])


rng = []
for j in range(6):
    if j >= 2:
        rng.append((-12, -1))          # abundance prior range
    else:
        lo, hi = wq(S[:, j], [0.002, 0.998])
        lo, hi = min(lo, truths[j]), max(hi, truths[j])
        pad = 0.08 * (hi - lo)
        rng.append((lo - pad, hi + pad))

plt.rcParams.update({"font.size": 9})
fig = plt.figure(figsize=(7.2, 7.2))
corner.corner(S, weights=w, labels=labels, bins=20, smooth=1.0, fig=fig, range=rng,
              quantiles=[0.16, 0.5, 0.84], levels=(0.393, 0.865),
              truths=truths, truth_color=RED, color="#2E5C8A",
              plot_datapoints=False, fill_contours=True,
              label_kwargs=dict(fontsize=9), max_n_ticks=3, labelpad=0.18)
axes = np.array(fig.axes).reshape(6, 6)
for i, ul in upper.items():
    axes[i, i].axvline(ul, color=RED, ls="--", lw=1.2)
    for r in range(i + 1, 6):
        axes[r, i].axvline(ul, color=RED, ls="--", lw=1.0)
for ax in fig.axes:
    ax.tick_params(labelsize=7)
fig.legend(handles=[Line2D([], [], color="#2E5C8A", lw=6, alpha=0.6, label="This work (posterior)"),
                    Line2D([], [], color=RED, lw=1.5, label="Madhusudhan et al. 2023"),
                    Line2D([], [], color=RED, lw=1.2, ls="--", label="published 95% upper limit")],
           loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=8, frameon=False)
fig.text(0.55, 0.80, "K2-18 b, JWST NIRISS + NIRSpec\nTask D retrieval", fontsize=9, ha="left")
fig.savefig(here / "assignment3_taskD_corner.png", dpi=400, bbox_inches="tight")
print("saved", here / "assignment3_taskD_corner.png")
