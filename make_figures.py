"""Make the two report figures from the main experiment summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_charts(result: dict, output: Path) -> None:
    """Render normalized IDV(5) score paths and averaged contribution shares."""
    methods = {c['method']: c for c in result['comparisons'] if c['budget'] == 0.01}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, NullFormatter, NullLocator
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#25334a",
                         "xtick.color": "#25334a", "ytick.color": "#25334a"})

    def save(fig, name):
        """Write a print-resolution PNG and release its plotting state."""
        fig.savefig(output / (name + ".png"), dpi=250, facecolor="white", bbox_inches="tight", pad_inches=.06)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(4.25, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, method in zip(axes, ("PCA", "DPCA+EWMA")):
        trace = methods[method]["idv5_median_score_trace"]
        hours = [(sample - result['fault_onset_label']) * result['sampling_minutes'] / 60 for sample in trace["sample"]]
        ax.axvspan(0, 1, color="#e4f4ef", lw=0)
        ax.axvline(0, color="#6d7486", lw=.8, ls=":")
        ax.axhline(1, color="#35445a", lw=.9, ls="--", label="Alarm cutoff")
        ax.plot(hours, trace["t2_over_alarm_cutoff"], color="#1d6495", lw=1.3, label="T²")
        ax.plot(hours, trace["q_over_alarm_cutoff"], color="#a34821", lw=1.3, label="Q")
        ax.set_yscale("log")
        ax.set_yticks([.25, 1, 4, 16])
        ax.set_yticklabels(["0.25", "1", "4", "16"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-3, 11.95)
        ax.set_title(method.replace("+", " + "), loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", linewidth=.45, alpha=.3)
    axes[0].legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    axes[-1].set_xlabel("Hours from first fault-labelled sample")
    fig.supylabel("Median statistic / alarm cutoff", fontsize=9)
    save(fig, "trace")

    fig, ax = plt.subplots(figsize=(4.45, 2.12), layout="constrained")
    data = methods["DPCA+EWMA"]["idv5_first_alarm_contributions"]
    top = sorted(data, key=data.get, reverse=True)[:5]
    label = {"xmeas_11": "Separator temperature", "xmeas_22": "Separator cooling-water outlet temp."}
    bars = ax.barh([label.get(k, k) for k in top], [data[k] for k in top],
                   color=["#006b65", "#006b65", "#92aac0", "#92aac0", "#92aac0"], height=.62)
    ax.bar_label(bars, [f"{data[k]:.1%}" for k in top], padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, .15)
    ax.set_xticks([0, .05, .10, .15])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Mean contribution share")
    ax.grid(axis="x", linewidth=.45, alpha=.3)
    ax.set_axisbelow(True)
    save(fig, "contributions")


def main() -> None:
    """Load measured summary data and write the two named figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    make_charts(json.loads(args.summary.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
