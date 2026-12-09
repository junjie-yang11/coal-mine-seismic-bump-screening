"""Draw the feature ablation figures from verified outer-fold results."""

import csv
import math
import os
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


MM_PER_INCH = 25.4
WIDTH_MM = 167
DPI = 600
INK = "#212931"
GRAY = "#727D87"
GRID = "#DFE5EA"
GROUPS = (18, 3, 15)
GROUP_COLOR = {18: "#236B98", 3: "#A35D1B", 15: "#277465"}
GROUP_MARK = {18: "o", 3: "s", 15: "^"}
MODEL_MARK = {"LR": "o", "RF": "D", "RBF-SVM": "^", "XGBoost": "x"}
FOLDS = tuple(range(1, 6))


def configure_fonts(font_file, bold_font_file):
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular = font_file or windows_fonts / "msyh.ttc"
    bold = bold_font_file or windows_fonts / "msyhbd.ttc"
    if regular.is_file():
        font_manager.fontManager.addfont(regular)
        family = font_manager.FontProperties(fname=regular).get_name()
        if bold.is_file():
            font_manager.fontManager.addfont(bold)
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        candidates = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei")
        family = next((name for name in candidates if name in available), None)
        if family is None:
            raise RuntimeError("Install a Chinese sans-serif font or use --font.")

    mpl.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.labelpad": 4,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.borderaxespad": 0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": None,
        "savefig.facecolor": "white",
    })


def read_rows(path, key_columns, expected):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[column] if column == "model" else int(row[column]) for column in key_columns)
            if key in rows or key not in expected:
                raise ValueError(f"Unexpected or duplicate key in {path.name}: {key}")
            rows[key] = row
    if rows.keys() != expected:
        raise ValueError(f"Missing rows in {path.name}: {sorted(expected - rows.keys())}")
    return rows


def load_results(directory, archive_metrics):
    model_folds = {(model, fold) for model in MODEL_MARK for fold in FOLDS}
    all_keys = {(group, model, fold) for group in GROUPS for model, fold in model_folds}
    key_columns = ("feature_count", "model", "outer_fold")
    metrics = read_rows(directory / "outer_fold_metrics.csv", key_columns, all_keys)
    tie_rows = read_rows(directory / "score_tie_audit.csv", key_columns, all_keys)
    paired = read_rows(directory / "paired_fold_differences.csv", ("model", "outer_fold"), model_folds)
    ap = {key: float(row["ap"]) for key, row in metrics.items()}
    distinct = {key: int(row["distinct_scores"]) for key, row in tie_rows.items()}
    for key, row in metrics.items():
        test_rows = int(row["n"])
        if not (0 <= ap[key] <= 1 and 0 < distinct[key] <= test_rows == int(tie_rows[key]["test_rows"])):
            raise ValueError(f"Invalid AP or score counts: {key}")

    deltas = {}
    for (model, fold), row in paired.items():
        for group in (3, 15):
            observed = float(row[f"delta_ap_18_minus_{group}"])
            reference = ap[18, model, fold] - ap[group, model, fold]
            if not math.isclose(observed, reference, rel_tol=0, abs_tol=1e-14):
                raise ValueError(f"AP difference does not match the same folds: {(group, model, fold)}")
            deltas[group, model, fold] = observed

    archive_keys = {(model, fold) for model in (*MODEL_MARK, "Dummy") for fold in FOLDS}
    original = read_rows(archive_metrics, ("model", "outer_fold"), archive_keys)
    dummy_folds = []
    for fold in FOLDS:
        row = original["Dummy", fold]
        dummy_ap = float(row["ap"])
        if not math.isclose(dummy_ap, int(row["positives"]) / int(row["n"]), rel_tol=0, abs_tol=1e-14):
            raise ValueError(f"The constant-score AP must equal the held-out prevalence: fold {fold}")
        dummy_folds.append(dummy_ap)
    return ap, deltas, distinct, mean(dummy_folds)


def panel_title(ax, letter, title):
    ax.text(0, 1.075, letter, transform=ax.transAxes, fontsize=10, weight="bold", va="baseline")
    ax.text(0.075, 1.075, title, transform=ax.transAxes, fontsize=9, va="baseline")


def draw_ablation_deltas(deltas):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM / MM_PER_INCH, 70 / MM_PER_INCH), sharey=True)
    fig.subplots_adjust(left=0.124, right=0.976, bottom=0.255, top=0.841, wspace=0.22)
    configurations = (
        ("a", 3, (-0.014, 0.322), [0, 0.10, 0.20, 0.30]),
        ("b", 15, (-0.044, 0.089), [-0.04, 0, 0.04, 0.08]),
    )
    for ax, (letter, group, limits, ticks) in zip(axes, configurations, strict=True):
        panel_title(ax, letter, f"18 项 − {group} 项")
        ax.set_xlim(*limits)
        ax.set_ylim(len(MODEL_MARK) - 0.43, -0.6)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.set_yticks(range(len(MODEL_MARK)), MODEL_MARK)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.axvline(0, color=GRAY, linewidth=0.85, linestyle=(0, (4, 3)), zorder=2)

        for row, model in enumerate(MODEL_MARK):
            scores = [deltas[group, model, fold] for fold in FOLDS]
            ax.plot(scores, [row + (fold - 3) * 0.167 for fold in FOLDS],
                    linestyle="none", marker=GROUP_MARK[group], markersize=3.55,
                    markerfacecolor="white", markeredgecolor=GROUP_COLOR[group],
                    markeredgewidth=0.85, zorder=3)
    fig.text(0.550, 0.105, "同一外层测试折的 AP 差值", ha="center", va="baseline")
    fig.text(0.550, 0.035, "两面板横轴刻度不同", ha="center", va="baseline", color="#565F66", fontsize=8)
    return fig


def draw_score_ties(distinct):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH_MM / MM_PER_INCH, 88 / MM_PER_INCH))
    fig.subplots_adjust(left=0.100, right=0.984, bottom=0.267, top=0.875, wspace=0.29)
    panel_title(left, "a", "3 项分级特征（各模型计数相同）")
    panel_title(right, "b", "18 项与 15 项特征")
    for ax in (left, right):
        ax.set_xlim(0.5, 5.5)
        ax.set_xticks(FOLDS)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
    left.set_ylabel("不同预测分数的数量")
    left.set_ylim(7.8, 14.2)
    left.set_yticks(range(8, 15))
    right.set_ylim(284, 532)
    right.set_yticks([300, 350, 400, 450, 500])

    grade_values = []
    for fold in FOLDS:
        values = {distinct[3, model, fold] for model in MODEL_MARK}
        if len(values) != 1:
            raise ValueError(f"The 3-input models differ in the count of distinct scores in fold {fold}.")
        grade_values.append(values.pop())
    left.plot(FOLDS, grade_values, linestyle="none", marker=GROUP_MARK[3], markersize=4.8,
              color=GROUP_COLOR[3], markerfacecolor="white", markeredgewidth=1.1, zorder=3)

    for group, group_offset in ((18, -0.243), (15, 0.243)):
        for index, (model, marker) in enumerate(MODEL_MARK.items()):
            offset = group_offset + (index - 1.5) * 0.111
            right.plot([fold + offset for fold in FOLDS], [distinct[group, model, fold] for fold in FOLDS],
                       linestyle="none", marker=marker, markersize=2.7,
                       markeredgewidth=0.65, color=GROUP_COLOR[group], zorder=3)

    fig.text(0.542, 0.131, "外层测试折", ha="center", va="baseline")
    group_handles = [Line2D([], [], color=GROUP_COLOR[group], linewidth=1.8) for group in (18, 15)]
    model_handles = [Line2D([], [], linestyle="none", marker=marker, markersize=4.0, color=INK)
                     for marker in MODEL_MARK.values()]
    fig.legend(group_handles + model_handles, ["18 项", "15 项", *MODEL_MARK],
               loc="lower center", bbox_to_anchor=(0.542, 0.035), ncols=6,
               handlelength=1.1, handletextpad=0.40, columnspacing=1.05, fontsize=8.5)
    return fig


def export_figure(fig, output, qa, stem):
    fig.savefig(qa / f"{stem}.svg")
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.png", dpi=DPI)
    plt.close(fig)
