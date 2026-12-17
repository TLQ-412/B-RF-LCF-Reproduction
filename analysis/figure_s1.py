from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.stats import spearmanr
import json
def render(bands, extent, destination):
    style = {
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "savefig.facecolor": "white", "axes.edgecolor": "#5F6772",
    }
    with mpl.rc_context(style):
        fig, axs = plt.subplots(1, 3, figsize=(8, 4.1), sharex=True, sharey=True,
                                layout="constrained")
        titles = ["WorldClim 2.1\n1970–2000", "CHELSA 2.1\n1981–2010", "CHELSA − WorldClim"]
        seq = mpl.colormaps["viridis"].with_extremes(bad="#EEF0F2")
        diff = mpl.colormaps["RdBu_r"].with_extremes(bad="#EEF0F2")
        for panel, ax in enumerate(axs):
            low, high = (0, 1) if panel < 2 else (-1, 1)
            image = ax.imshow(np.ma.masked_invalid(bands[panel]), extent=extent, origin="upper",
                              interpolation="nearest", vmin=low, vmax=high,
                              cmap=seq if panel < 2 else diff)
            ax.set_title(titles[panel], fontweight="medium")
            ax.set_aspect(1 / np.cos(np.deg2rad((extent[2]+extent[3])/2)))
            ax.set_xticks([170, 175], ["170° E", "175° E"])
            ax.set_yticks([-45, -40, -35], ["45° S", "40° S", "35° S"])
            ax.tick_params(length=3, color="#5F6772", pad=2)
            if panel == 1:
                fig.colorbar(image, ax=axs[:2], orientation="horizontal", pad=.055,
                             shrink=.85, label="Relative suitability score", ticks=[0, .25, .5, .75, 1])
            if panel == 2:
                fig.colorbar(image, ax=ax, orientation="horizontal", pad=.055,
                             label="Difference in score", ticks=[-1, -.5, 0, .5, 1])
        fig.suptitle(r"$\it{Asplenium\ hookerianum}$  |  B-RF-LCF, outer fold 0", fontsize=12)
        fig.savefig(destination / "suitability_map_comparison.png", dpi=600)
        fig.savefig(destination / "suitability_map_comparison.pdf", dpi=600)
        plt.close(fig)



source = Path(sys.argv[1])
output = Path(sys.argv[2])
with rasterio.open(source) as src:
    bands = src.read(masked=True).filled(np.nan)
    b = src.bounds
    extent = (b.left, b.right, b.bottom, b.top)
valid = np.isfinite(bands).all(axis=0)
x, y, d = bands[:, valid]
assert len(d)==416993 and np.max(np.abs(y-x-d)) < 1e-6
rho=float(spearmanr(x,y).statistic)
assert round(rho,3)==0.612
render(bands,extent,output)
for ext in ['pdf','png']:
    (output / ('suitability_map_comparison.'+ext)).replace(output / ('Figure_S1.'+ext))
(output / 'map_check.json').write_text(json.dumps(dict(cells=len(x),spearman=rho),indent=2))
