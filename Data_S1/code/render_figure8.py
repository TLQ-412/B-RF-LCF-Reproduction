"""Replot the frozen reliability series with its PB label target."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

source = Path(__file__).resolve().parents[1] / "paired_results/Figure_08_points.csv"
bins = pd.read_csv(source)
models = [("RF", "RF"), ("L-Conformer", "L-Conformer"), ("B-RF-LCF", "B-RF-LCF"),
          ("GAM", "GAM"), ("EWE", "EWE"), ("OWE", "OWE")]
folder = Path(sys.argv[1])
folder.mkdir(parents=True,exist_ok=True)
with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.titlesize": 9, "axes.labelsize": 7.6,
                     "axes.spines.top": False, "axes.spines.right": False}):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.9), layout="constrained")
    observed = []
    for i, ((model, title), ax) in enumerate(zip(models, axes.ravel())):
        values = bins[bins.Model.eq(model)].groupby("Bin", as_index=False)[["Mean_Predicted", "Observed_Rate"]].mean()
        assert len(values) == 10
        observed.append(values.assign(Model=title))
        ax.plot([0, 1], [0, 1], "--", color="#626262", linewidth=.75)
        ax.plot(values.Mean_Predicted, values.Observed_Rate, "o-", color="#0072B2", markersize=3, linewidth=1.2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted score", ylabel="Fraction of sampled presences")
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.set_title(f"({chr(97+i)}) {title}", loc="left")
        ax.set_aspect("equal", adjustable="box")
    for ext in ("pdf", "svg", "png", "tiff"):
        options = {"pil_kwargs": {"compression":"tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(folder / f"Figure_08.{ext}", dpi=1000, facecolor="white", **options)
    plt.close(fig)
pd.concat(observed, ignore_index=True).to_csv(folder / "Figure_08_points.csv", index=False)
print("Six fixed source series plotted in PDF, SVG, PNG and TIFF.")
