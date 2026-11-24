"""Assignment 4 · Phase 2 绘图函数（matplotlib，Agg 后端）。

只负责把已经算好的结果画成图，不参与模型拟合或指标计算。所有图保存到
``assignment4/figures/``；每次调用都会显式写入文件，不在导入时执行任何绘图。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.tree import plot_tree

CJK_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
)


def setup() -> str:
    """选择可用的中文字体、修正负号显示；返回所选字体名。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in CJK_CANDIDATES:
        if name in available:
            chosen = name
            break
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    return chosen


def _save(fig, out_path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _annotate_heatmap(ax, data, fmt) -> None:
    """在热力图单元格内写数值，深色底用白字。"""
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return
    low, high = float(finite.min()), float(finite.max())
    span = high - low if high > low else 1.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if not np.isfinite(value):
                continue
            color = "white" if (value - low) / span > 0.55 else "black"
            ax.text(j, i, fmt.format(value), ha="center", va="center", color=color, fontsize=8)


def heatmap(pivot: pd.DataFrame, out_path, title: str, xlabel: str, ylabel: str,
            cbar_label: str, fmt: str = "{:.4f}", cmap: str = "viridis") -> Path:
    """单张热力图（行 = ylabel，列 = xlabel）。"""
    data = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(
        figsize=(max(5.0, 1.25 * pivot.shape[1] + 2.0), max(4.0, 0.6 * pivot.shape[0] + 2.0))
    )
    image = ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [str(c) for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), [str(i) for i in pivot.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(False)
    _annotate_heatmap(ax, data, fmt)
    fig.colorbar(image, ax=ax, label=cbar_label)
    return _save(fig, out_path)


def heatmap_panels(panels, out_path, xlabel: str, ylabel: str, cbar_label: str,
                   suptitle: str, fmt: str = "{:.4f}", cmap: str = "viridis") -> Path:
    """把多个「透视表 + 子图标题（可选 vmin/vmax）」并排画成热力图。

    每项为 ``(pivot, title)`` 或 ``(pivot, title, vmin, vmax)``；给出 vmin/vmax 时该子图
    使用固定色标范围，便于在两个子图之间直接比较颜色深浅。
    """
    count = len(panels)
    width = max(4.2, 1.15 * panels[0][0].shape[1] + 1.8)
    height = max(3.6, 0.55 * panels[0][0].shape[0] + 2.0)
    fig, axes = plt.subplots(1, count, figsize=(width * count, height))
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        pivot, subtitle = panel[0], panel[1]
        limits = {} if len(panel) < 4 else {"vmin": panel[2], "vmax": panel[3]}
        data = pivot.to_numpy(dtype=float)
        image = ax.imshow(data, cmap=cmap, aspect="auto", **limits)
        ax.set_xticks(range(pivot.shape[1]), [str(c) for c in pivot.columns])
        ax.set_yticks(range(pivot.shape[0]), [str(i) for i in pivot.index])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(False)
        _annotate_heatmap(ax, data, fmt)
        fig.colorbar(image, ax=ax, label=cbar_label)
    fig.suptitle(suptitle)
    fig.tight_layout()
    return _save(fig, out_path)


def line_figure(series, out_path, xlabel: str, ylabel: str, title: str,
                xscale: str | None = None, xhline: float | None = None,
                annotate: str | None = None) -> Path:
    """折线图：``series`` 为 (x 值, y 值, 图例标签) 的序列。"""
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for x, y, label in series:
        ax.plot(x, y, marker="o", label=label)
    if xscale:
        ax.set_xscale(xscale)
    if xhline is not None:
        ax.axhline(xhline, color="grey", linestyle="--", linewidth=1.0,
                   label=f"参考值 {xhline:g}")
    if annotate:
        ax.annotate(annotate, xy=(0.02, 0.96), xycoords="axes fraction", fontsize=9, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    return _save(fig, out_path)


def two_panel_lines(left, right, out_path, left_title: str, right_title: str,
                    left_ylabel: str, right_ylabel: str, xlabel: str,
                    xscale: str | None = None, suptitle: str | None = None) -> Path:
    """左右两个折线子图；``left`` / ``right`` 为 (x, y, label) 序列。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for ax, series, subtitle, ylabel in (
        (axes[0], left, left_title, left_ylabel),
        (axes[1], right, right_title, right_ylabel),
    ):
        for x, y, label in series:
            ax.plot(x, y, marker="o", label=label)
        if xscale:
            ax.set_xscale(xscale)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.legend(fontsize=9)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return _save(fig, out_path)


def confusion(cm, labels, out_path, title: str, model_label: str) -> Path:
    """2×2 混淆矩阵热力图：行是真实标签，列是预测标签。"""
    data = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(data, cmap="Blues")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{int(data[i, j])}", ha="center", va="center",
                    color="white" if data[i, j] > data.max() / 2 else "black", fontsize=13)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(f"{title}\n{model_label}")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="样本数")
    return _save(fig, out_path)


def tree_structure(estimator, feature_names, out_path, title: str,
                   max_depth: int | None = 2) -> Path:
    """画决策树结构；``max_depth`` 控制显示层数，完整结构另行保存为文本。"""
    fig, ax = plt.subplots(figsize=(13.0, 7.0))
    plot_tree(
        estimator,
        feature_names=list(feature_names),
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        max_depth=max_depth,
        ax=ax,
        fontsize=8,
    )
    ax.set_title(title)
    return _save(fig, out_path)


def coef_path(coef_df: pd.DataFrame, out_path, title: str) -> Path:
    """岭回归系数路径：x 为 alpha（对数刻度），每条线对应一个标准化特征。"""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for feature, group in coef_df.groupby("feature", sort=False):
        ordered = group.sort_values("alpha")
        ax.plot(ordered["alpha"], ordered["coefficient"], marker="o", markersize=3,
                label=feature)
    ax.set_xscale("log")
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.set_xlabel("正则化强度 alpha（对数刻度）")
    ax.set_ylabel("标准化特征系数")
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=7, loc="best")
    return _save(fig, out_path)


def corr_heatmap(corr: pd.DataFrame, out_path, title: str) -> Path:
    """特征相关矩阵热力图。"""
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    image = ax.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    names = [str(c) for c in corr.columns]
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Pearson 相关系数")
    return _save(fig, out_path)
