"""Regenerate the model-comparison paper's Table 4 and Fig. 1–6 and A7."""

import argparse
import csv
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "实验"
RESULTS = ROOT / "补充分析" / "特征消融" / "results"


def table4(output, scores, models, folds):
    with (output / "table4.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "ap_18", "ap_3", "ap_15", "delta_18_minus_3", "delta_18_minus_15"))
        for model in models:
            means = [fmean(scores[group, model, fold] for fold in folds) for group in (18, 3, 15)]
            paired = [
                fmean(scores[18, model, fold] - scores[group, model, fold] for fold in folds)
                for group in (3, 15)
            ]
            writer.writerow((model, *(f"{x:.4f}" for x in means), *(f"{x:+.4f}" for x in paired)))


def rebuild(output):
    import core_figures
    import journal_figures
    import plot_ablation_figures
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    full_metrics = BASELINE / "results" / "outer_metrics.csv"
    scores, baseline, counts = core_figures.load_data(RESULTS, full_metrics=full_metrics)
    table4(output, scores, core_figures.MODELS, core_figures.FOLDS)

    numeric, labels = journal_figures.load_records(BASELINE / "data" / "seismic-bumps.arff")
    with mpl.rc_context():
        journal_figures.configure_fonts(None, None)
        for name, figure in (
            ("fig01", journal_figures.draw_data(numeric, labels)),
            ("fig02", journal_figures.draw_correlations(numeric)),
        ):
            figure.savefig(output / f"{name}.png", dpi=600)
            figure.savefig(output / f"{name}.pdf")
            plt.close(figure)

    with mpl.rc_context():
        core_figures.configure()
        for name, figure in (
            ("fig03", core_figures.draw_workflow(counts)),
            ("fig04", core_figures.draw_fold_comparison(scores, baseline)),
            ("fig05", core_figures.draw_feature_panels(scores, baseline)),
        ):
            core_figures.save(figure, output, name)

    _, deltas, distinct, _ = plot_ablation_figures.load_results(RESULTS, full_metrics)
    with mpl.rc_context():
        plot_ablation_figures.configure_fonts(None, None)
        for name, figure in (
            ("fig06", plot_ablation_figures.draw_ablation_deltas(deltas)),
            ("figA7", plot_ablation_figures.draw_score_ties(distinct)),
        ):
            plot_ablation_figures.export_figure(figure, output, output, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the rebuilt table and figures")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="model-comparison-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        rebuild(out)
