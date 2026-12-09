"""Draw the manuscript workflow and AP figures from the archived experiment CSVs."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator


MODELS = ("LR", "RF", "RBF-SVM", "XGBoost")
FOLDS = (1, 2, 3, 4, 5)
GROUPS = (18, 3, 15)
AP_TOL = 1e-12
STYLES = {
    "LR": ("#24678D", "o"),
    "RF": ("#263747", "D"),
    "RBF-SVM": ("#805277", "^"),
    "XGBoost": ("#A05C23", "s"),
}
INK = "#202D36"
REFERENCE = "#687884"
GRID = "#DDE5E9"
MM = 25.4
WIDTH = 167.0


def configure(font_path=None):
    if font_path is None:
        windows_fonts = Path("C:/Windows/Fonts")
        if (windows_fonts / "msyh.ttc").is_file():
            font_path = windows_fonts / "msyh.ttc"
            font_manager.fontManager.addfont(windows_fonts / "msyhbd.ttc")
    if font_path is not None:
        font_manager.fontManager.addfont(font_path)
        cjk = font_manager.FontProperties(fname=font_path).get_name()
    else:
        available = {entry.name for entry in font_manager.fontManager.ttflist}
        cjk = next((name for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei") if name in available), None)
        if cjk is None:
            raise RuntimeError("Use --font to supply a Chinese sans-serif font.")
    mpl.rcParams.update({
        "font.family": [cjk, "DejaVu Sans"],
        "font.size": 8.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": REFERENCE,
        "axes.linewidth": .72,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def unique_rows(rows, make_key):
    out = {make_key(row): row for row in rows}
    if len(out) != len(rows):
        raise ValueError("An archived table contains duplicate entries.")
    return out


def load_data(folder, *, full_metrics=None):
    outer = unique_rows(
        read_csv(full_metrics or folder / "outer_metrics.csv"), lambda r: (r["model"], int(r["outer_fold"])),
    )
    ablation = unique_rows(
        read_csv(folder / "outer_fold_metrics.csv"),
        lambda r: (int(r["feature_count"]), r["model"], int(r["outer_fold"])),
    )
    pairs = unique_rows(
        read_csv(folder / "paired_fold_differences.csv"), lambda r: (r["model"], int(r["outer_fold"])),
    )
    if set(outer) != {(m, k) for m in (*MODELS, "Dummy") for k in FOLDS}:
        raise ValueError("The original experiment must contain all five outcomes per model and baseline.")
    if set(ablation) != {(g, m, k) for g in GROUPS for m in MODELS for k in FOLDS}:
        raise ValueError("The feature comparison must contain all 60 outcomes.")
    if set(pairs) != {(m, k) for m in MODELS for k in FOLDS}:
        raise ValueError("The paired comparison must contain all 20 model/fold matches.")
    ap = {key: float(row["ap"]) for key, row in ablation.items()}
    baseline = fmean(float(outer["Dummy", k]["ap"]) for k in FOLDS)
    counts = tuple(sum(int(outer["Dummy", k][field]) for k in FOLDS) for field in ("n", "positives"))
    if counts != (2584, 170) or f"{baseline:.4f}" != "0.0658":
        raise ValueError("Unexpected sample totals or baseline.")
    for (model, fold), pair in pairs.items():
        source = outer[model, fold]
        if not isclose(ap[18, model, fold], float(source["ap"]), abs_tol=AP_TOL, rel_tol=0):
            raise ValueError(f"Full-input AP disagrees for {model}, fold {fold}.")
        for group in GROUPS:
            row = ablation[group, model, fold]
            if (row["n"], row["positives"]) != (source["n"], source["positives"]):
                raise ValueError("Mismatched test fold sizes.")
            if not isclose(ap[group, model, fold], float(pair[f"ap_{group}"]), abs_tol=AP_TOL, rel_tol=0):
                raise ValueError("The ablation and paired data disagree.")
        for group in (3, 15):
            delta = ap[18, model, fold] - ap[group, model, fold]
            if not isclose(delta, float(pair[f"delta_ap_18_minus_{group}"]), abs_tol=AP_TOL, rel_tol=0):
                raise ValueError("A paired AP difference disagrees with the archived contrast.")
    return ap, baseline, counts


def draw_workflow(counts):
    height = 105.0
    fig = plt.figure(figsize=(WIDTH / MM, height / MM))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    bounds = []

    def card(x, y, w, h, heading, detail, *, accent=False, muted=False):
        fill = "#E9F2F8" if accent else "#F4F6F8" if muted else "#FFFFFF"
        line = "#517C99" if accent else "#8295A2"
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=1.35",
            facecolor=fill, edgecolor=line, linewidth=.83, zorder=2,
        )
        ax.add_patch(patch)
        top = ax.text(x + w / 2, y + h / 2 + 2.1, heading, ha="center", va="center",
                      weight="bold", fontsize=9.4, zorder=3)
        bottom = ax.text(x + w / 2, y + h / 2 - 2.6, detail, ha="center", va="center",
                         fontsize=7.9, color="#354D5C", zorder=3)
        bounds.append((patch, (top, bottom)))

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", shrinkA=0, shrinkB=0,
                                     mutation_scale=8.5, linewidth=.8, color=REFERENCE, zorder=1))

    records, positives = counts
    card(12, 90, 143, 13, "UCI Seismic Bumps", f"{records:,} 条记录，18 项输入，{positives} 条正例")
    card(12, 74, 143, 11, "共同外层分层分组五折", "三组输入与四种算法共用原有分区", accent=True)
    card(4, 55, 110, 13, "外层训练集", "18 项完整输入、3 项危险等级、15 项其他班次信息")
    card(120, 55, 43, 13, "外层测试集", "仅用于评分与评价", muted=True)
    card(4, 38, 56, 12, "内层五折网格搜索", "逐组逐模型取最高平均 AP")
    card(66, 38, 51, 12, "按所选配置重拟合", "使用全部外层训练记录")
    card(4, 20, 56, 12, "完整组训练内折外评分", "按所选配置评分，以 F₂ 选阈值")
    card(66, 20, 97, 12, "在外层测试折生成预测分数", "各组独立评分，汇总五折结果", accent=True)
    card(4, 1, 56, 12, "外层冻结阈值判定", "完整组另作等名额对照", muted=True)
    card(68, 1, 46, 12, "完整输入四模型比较", "平均 AP、ROC-AUC", accent=True)
    card(119, 1, 44, 12, "18、3、15 特征组对照", "同模型、同测试折比较", muted=True)

    arrow((83.5, 90), (83.5, 85))
    ax.plot([59, 141.5], [71, 71], color=REFERENCE, lw=.8)
    ax.plot([83.5, 83.5], [74, 71], color=REFERENCE, lw=.8)
    arrow((59, 71), (59, 68))
    arrow((141.5, 71), (141.5, 68))
    arrow((32, 55), (32, 50))
    arrow((60, 44), (66, 44))
    arrow((32, 38), (32, 32))
    arrow((91.5, 38), (91.5, 32))
    arrow((141.5, 55), (141.5, 32))
    for x in (32, 91, 141):
        arrow((x, 20), (x, 13))
    ax.plot([66, 63, 63], [26, 26, 7], color=REFERENCE, lw=.8, zorder=1)
    arrow((63, 7), (60, 7))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for box, labels in bounds:
        box_extent = box.get_window_extent(renderer).padded(-2 * fig.dpi / 72)
        for text in labels:
            label = text.get_window_extent(renderer)
            if not all(box_extent.contains(x, y) for x, y in (label.min, label.max)):
                raise ValueError(f"Workflow label exceeds its card: {text.get_text()}")
    return fig


def grid_axes(columns, height, *, bottom=.225, left=.103, right=.977, top=.775, space=.30):
    fig, axes = plt.subplots(1, columns, figsize=(WIDTH / MM, height / MM))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=space)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.56)
        ax.tick_params(axis="both", width=.65, length=2.7, pad=2.7)
    return fig, axes


def panel_heading(ax, letter, text):
    ax.text(0, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=10, va="bottom")
    ax.text(.105, 1.06, text, transform=ax.transAxes, weight="bold", fontsize=8.8, va="bottom")


def mark(ax, xs, ys, model, *, size=23, filled=True):
    color, marker = STYLES[model]
    ax.scatter(xs, ys, s=size, marker=marker, facecolors=color if filled else "white",
               edgecolors=color, linewidths=.85, zorder=4)


def refline(ax, y=0):
    return ax.axhline(y, color=REFERENCE, linewidth=.85, linestyle=(0, (4, 3)), zorder=2)


def draw_fold_comparison(ap, baseline):
    fig, (left, right) = grid_axes(2, 83.0, bottom=.19, top=.79, space=.34)
    panel_heading(left, "a", "四模型外层逐折 AP")
    panel_heading(right, "b", "RF 与其余模型的同折 AP 差")
    left.set_ylabel("平均精确率（AP）", labelpad=3)
    right.set_ylabel("AP 差值（RF 减对照模型）", labelpad=3)
    for ax in (left, right):
        ax.set(xlim=(.55, 5.45), xticks=FOLDS, xlabel="外层测试折")

    left.set_ylim(0, .455)
    left.yaxis.set_major_locator(MultipleLocator(.1))
    refline(left, baseline)
    for model, dx in zip(MODELS, (-.229, -.076, .076, .229), strict=True):
        mark(left, [fold + dx for fold in FOLDS], [ap[18, model, fold] for fold in FOLDS], model)
    right.set_ylim(-.148, .119)
    right.set_yticks([-.1, -.05, 0, .05, .10])
    refline(right)
    for model, dx in zip(("LR", "RBF-SVM", "XGBoost"), (-.18, 0, .18), strict=True):
        mark(right, [fold + dx for fold in FOLDS],
             [ap[18, "RF", fold] - ap[18, model, fold] for fold in FOLDS], model)
    legend = []
    for model, (color, marker) in STYLES.items():
        legend.append(Line2D([], [], marker=marker, color=color, ls="none", markersize=4.4, label=model))
    legend.append(Line2D([], [], color=REFERENCE, linewidth=.85, ls=(0, (4, 3)),
                         label=f"（a）恒定评分基线 {baseline:.4f}"))
    fig.legend(handles=legend, ncol=5, loc="upper center", bbox_to_anchor=(.52, .991),
               fontsize=8, columnspacing=1.25, handletextpad=.36)
    return fig


def draw_feature_panels(ap, baseline):
    fig, axes = grid_axes(3, 82.0, left=.087, right=.987, bottom=.195, top=.865, space=.12)
    titles = ("18 项 · 完整输入", "3 项 · 已有危险等级", "15 项 · 其他班次信息")
    model_positions = (0, .9, 1.99, 3.16)
    offsets = (-.29, -.145, 0, .145, .29)
    for i, (ax, group, title) in enumerate(zip(axes, GROUPS, titles, strict=True)):
        panel_heading(ax, "abc"[i], title)
        ax.set(xlim=(-.48, 3.63), ylim=(0, .455), xticks=model_positions, xticklabels=MODELS)
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        ax.tick_params(axis="x", labelsize=7.1, length=0, pad=4)
        if i:
            ax.tick_params(axis="y", labelleft=False, length=0)
        refline(ax, baseline)
        for column, model in zip(model_positions, MODELS, strict=True):
            values = [ap[group, model, fold] for fold in FOLDS]
            mark(ax, [column + j for j in offsets], values, model, size=10, filled=False)
            ax.hlines(fmean(values), column - .347, column + .347, color=STYLES[model][0], lw=1.65, zorder=3)
    axes[0].set_ylabel("外层测试折 AP", labelpad=3)
    legend = [
        Line2D([], [], marker="o", color=INK, ls="none", mfc="white", markersize=4.1, label="外层逐折 AP"),
        Line2D([], [], color=INK, lw=1.8, label="五折算术均值"),
        Line2D([], [], color=REFERENCE, lw=.85, ls=(0, (4, 3)), label=f"恒定评分基线 {baseline:.4f}"),
    ]
    fig.legend(handles=legend, ncol=3, loc="lower center", bbox_to_anchor=(.53, .035),
               fontsize=8, handletextpad=.52, columnspacing=1.55)
    return fig


def save(fig, output, stem, alignment=None):
    if alignment is not None:
        alignment(fig, json_out=output / f"{stem}.alignment.json", strict=True)
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.svg")
    fig.savefig(output / f"{stem}.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--alignment-tools", type=Path)
    args = parser.parse_args()

    alignment = None
    if args.alignment_tools is not None:
        sys.path.insert(0, str(args.alignment_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        alignment = require_matplotlib_panel_alignment

    configure(args.font)
    ap, baseline, counts = load_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    save(draw_workflow(counts), args.output, "fig03_workflow")
    save(draw_fold_comparison(ap, baseline), args.output, "fig04_fold_ap", alignment)
    save(draw_feature_panels(ap, baseline), args.output, "fig05_feature_groups", alignment)


if __name__ == "__main__":
    main()
