"""Draw the input-shift and monitoring correlation figures."""

import csv
from hashlib import sha256
import re

from redraw_figures import (
    GRAY, GRID, INK, MM_PER_INCH,
    configure_fonts, np, plt,
)
from matplotlib.ticker import PercentFormatter


DATA_SHA = "aabe512fab65b36d1dfb462650b75cfd8d99d8cc2723e8ecb4e6f5e1caccd5a7"
NEGATIVE = "#427591"
POSITIVE = "#8B541C"


def load_records(path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == DATA_SHA
    header, data = re.split(r"(?im)^@data\s*$", raw.decode("utf-8"), maxsplit=1)
    fields = re.findall(r"(?im)^@attribute\s+(\S+)\s+(\S+)", header)
    rows = list(csv.reader(line for line in data.splitlines() if line.strip() and not line.startswith("%")))
    assert len(rows) == 2584 and len(fields) == 19
    numeric = {
        name: np.array([float(row[i]) for row in rows])
        for i, (name, kind) in enumerate(fields) if kind.lower() == "real"
    }
    labels = np.array([int(row[-1]) for row in rows])
    assert np.bincount(labels).tolist() == [2414, 170]
    return numeric, labels


def draw_data(numeric, labels):
    figure, panels = plt.subplots(1, 2, figsize=(167 / MM_PER_INCH, 75 / MM_PER_INCH))
    figure.subplots_adjust(left=.13, right=.975, top=.865, bottom=.22, wspace=.37)
    counts = np.bincount(labels)
    ax, bx = panels

    ax.barh([0, 1], counts, height=.53, color=[NEGATIVE, POSITIVE])
    for position, count in enumerate(counts):
        ax.text(count + 42, position, f"{count:,}（{count / len(labels):.2%}）", va="center", fontsize=8)
    ax.set(yticks=[0, 1], yticklabels=["非危险", "危险"], xlim=(0, 3290), xlabel="班次记录数")
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=.6)
    ax.set_axisbelow(True)

    right = np.ceil(np.log10(1 + np.max(numeric["energy"])))
    for value, color, label in ((0, NEGATIVE, "非危险"), (1, POSITIVE, "危险")):
        energy = np.sort(np.log10(1 + numeric["energy"][labels == value]))
        x = np.r_[0, energy, right]
        y = np.r_[0, np.arange(1, len(energy) + 1) / len(energy), 1]
        bx.step(x, y, where="post", color=color, lw=1.25, label=label)
    bx.set(xlim=(0, right), ylim=(0, 1.02), ylabel="累积比例", xlabel="log₁₀(1 + E/J)")
    bx.set_yticks(np.linspace(0, 1, 5))
    bx.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bx.grid(axis="y", color=GRID, lw=.6)
    bx.legend(loc="lower right", fontsize=8)
    for panel, title in zip(panels, ("(a) 下一班次标签", "(b) 输入班次总能量")):
        panel.set_title(title, loc="left", fontweight="bold", pad=7)
    return figure


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def draw_correlations(numeric):
    fields = [name for name, values in numeric.items() if np.ptp(values) != 0]
    values = np.corrcoef([ranks(numeric[name]) for name in fields])
    assert len(fields) == 11
    matrix = np.ma.masked_where(np.triu(np.ones_like(values, dtype=bool), 1), values)
    fig = plt.figure(figsize=(167 / MM_PER_INCH, 122 / MM_PER_INCH))
    ax = fig.add_axes((.19, .22, .65, .76))
    color_ax = fig.add_axes((.86, .30, .022, .61))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    bar = fig.colorbar(image, cax=color_ax, ticks=[-1, -.5, 0, .5, 1])
    bar.set_label("Spearman ρ", labelpad=5)
    bar.ax.tick_params(labelsize=8)
    ax.set_xticks(range(len(fields)), labels=fields, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(fields)), labels=fields)
    ax.tick_params(axis="both", length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(len(fields)):
        for col in range(row + 1):
            value = values[row, col]
            precision = 3 if row != col and abs(value) >= .995 else 2
            text = f"{value:.{precision}f}".replace("-", "−")
            ax.text(col, row, text, fontsize=6.5, ha="center", va="center",
                    color="white" if abs(value) > .64 else INK)
    return fig
