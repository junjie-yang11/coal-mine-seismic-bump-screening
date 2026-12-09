"""Matplotlib style shared by the data figures."""

import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


MM_PER_INCH = 25.4
WIDTH_MM = 167
DPI = 600
INK = "#212931"
GRAY = "#727D87"
GRID = "#DFE5EA"
def configure_fonts(font_file, bold_font_file):
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular_file = font_file or windows_fonts / "msyh.ttc"
    bold_file = bold_font_file or windows_fonts / "msyhbd.ttc"
    if regular_file.is_file():
        font_manager.fontManager.addfont(regular_file)
        family = font_manager.FontProperties(fname=regular_file).get_name()
        if bold_file.is_file():
            font_manager.fontManager.addfont(bold_file)
    else:
        candidates = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei")
        available = {font.name for font in font_manager.fontManager.ttflist}
        family = next((candidate for candidate in candidates if candidate in available), None)
        if family is None:
            raise RuntimeError("Install a Chinese sans-serif font or use --font.")

    mpl.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
    })
