"""Generate the README overview entirely from archived evaluation tables."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=ROOT / "results")
parser.add_argument("--output", type=Path, default=None)
args = parser.parse_args()
R = args.results
df = pd.read_csv(R / "compression_sweep/medians.csv")
styles = [
    ("Mean", "Training mean", "#888888", ":"),
    ("Linear", "Linear", "#a36a13", "-"),
    ("PCHIP", "PCHIP", "#a36a13", "--"),
    ("Ridge", "Ridge", "#6686a6", ":"),
    ("Ridge XY", "Spatial ridge", "#15806b", "-"),
    ("CNN XY", "Spatial CNN", "#31598a", "-"),
]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained",
                        gridspec_kw={"width_ratios": [1.65, 1, 1]})
ax = axs[0]
for method, label, col, line in styles:
    d = df[df.method == method].sort_values("compression")
    ax.plot(100 * (1-d.points/612),d.relative_error_pct,label=label,
            c=col,ls=line,marker=".",ms=4,lw=1.6)
ax.set(yscale="log", xlabel="Samples removed (%)", ylabel="Relative RMS error (%)",
       title="Whole-curve reconstruction")
ax.grid(alpha=.22); ax.legend(fontsize=8, loc="upper left", ncol=2)
for ax,k,winner,col in zip(axs[1:],[100,25],["Ridge XY","CNN XY"],["#15806b","#31598a"]):
    c = pd.read_csv(R / f"precision_{k}/curvature_medians.csv")
    v = c[c["quantile"] == 99].set_index("method")["mae_pN"]
    methods = ["Linear", "PCHIP", winner]
    vals = [v[m] for m in methods]
    ax.barh([0,1,2],vals,color=["#a36a13","#c18a41",col])
    ax.set_yticks([0,1,2],["Linear","PCHIP","Spatial ridge" if k==100 else "Spatial CNN"])
    ax.invert_yaxis()
    ax.set_xlim(0,max(vals)*1.23)
    for i,b in enumerate(vals):
        ax.text(b+max(vals)*.02,i,f"{b:,.0f}",va="center",fontsize=9)
    ax.set(title=f"{100*(1-k/612):.1f}% removed",xlabel="Sharpest 1% MAE (pN)")
    ax.grid(axis="x",alpha=.22); ax.set_axisbelow(True)
dest = args.output or (R / "overview.png")
dest.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(dest,dpi=180)
plt.close(fig)
