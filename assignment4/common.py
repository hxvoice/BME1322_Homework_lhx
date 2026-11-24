"""Assignment 4 公共工具（Phase 1）：数据与固定折加载、管线构建、指标计算。

本模块只实现 PLAN 中 Phase 1 所需的最小功能：

- 以脚本所在目录（或显式指定的目录）为基准读取 ``heart_cleveland.csv`` 与 ``splits.json``；
- 校验课程固定的五折划分（整数性、范围、折内唯一、折间互斥、并集覆盖全部样本）；
- 构建「中位数填补 -> 标准化（可选）-> 模型」的 ``Pipeline``，预处理只在训练折上拟合；
- 计算分类 / 回归指标，执行逐折交叉验证并保留折外预测。

所有标签与特征均保持 CSV 原始行序、原始列序；缺失单元格保留为 NaN，交由 Pipeline 内的
``SimpleImputer`` 处理，不在全表上做任何预处理。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
#: 默认数据目录：本文件所在目录，使入口不依赖调用者的工作目录
DATA_DIR = Path(__file__).resolve().parent
DATA_FILE = "heart_cleveland.csv"
SPLITS_FILE = "splits.json"
SPLITS_KEY = "cleveland"
LABEL = "num"
FEATURE_DROP = (LABEL,)

CLS_METRICS = ("accuracy", "precision", "recall", "f1", "auc")
REG_METRICS = ("r2", "mae", "rmse")


def resolve_data_dir(data_dir=None) -> Path:
    """返回经过解析的数据目录，允许调用者显式指定。"""
    path = Path(data_dir) if data_dir is not None else DATA_DIR
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {path}")
    return path


def load_dataset(data_dir=None):
    """读取 CSV，返回 ``(X, y_cls, y_reg, feature_names)``。

    - ``X``：``float`` 矩阵，保持 CSV 的行序与列序，缺失保留为 NaN；
    - ``y_cls``：``(num > 0).astype(int)``；
    - ``y_reg``：原始 ``num``（0–4）；
    - ``feature_names``：特征列名列表，不含标签列。
    """
    path = resolve_data_dir(data_dir) / DATA_FILE
    df = pd.read_csv(path)
    missing_columns = [name for name in FEATURE_DROP if name not in df.columns]
    if missing_columns:
        raise KeyError(f"{path} 缺少必需的列: {missing_columns}")
    feature_names = [c for c in df.columns if c not in FEATURE_DROP]
    if not feature_names:
        raise ValueError(f"{path} 中没有可用特征列")

    X = df[feature_names].to_numpy(dtype=float)
    y_reg = df[LABEL].to_numpy(dtype=float)
    if np.isnan(y_reg).any():
        raise ValueError(f"{path} 的标签列 {LABEL} 含缺失值")
    y_cls = (y_reg > 0).astype(int)
    if not np.isin(y_cls, (0, 1)).all():
        raise ValueError("分类标签必须只有 0 / 1 两种取值")
    return X, y_cls, y_reg, feature_names


def _fold_index_array(values, fold_no: int, n: int) -> np.ndarray:
    """把单折的索引列表转为 int64 数组，并校验整数性、维度、范围与折内唯一性。"""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"第 {fold_no} 折不是一维索引列表（ndim={arr.ndim}）")
    if arr.size == 0:
        raise ValueError(f"第 {fold_no} 折为空")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"第 {fold_no} 折索引不是整数: dtype={arr.dtype}")
    idx = arr.astype(np.int64)
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(
            f"第 {fold_no} 折索引越界: 允许范围 [0, {n - 1}]，"
            f"实际范围 [{idx.min()}, {idx.max()}]"
        )
    if np.unique(idx).size != idx.size:
        raise ValueError(f"第 {fold_no} 折存在重复索引")
    return idx


def validate_splits(folds, n: int):
    """校验折划分，返回 ``[(train_idx, test_idx), ...]``。

    要求：每折索引为整数且在 ``[0, n)`` 内、折内无重复、折间互斥、测试集并集恰好覆盖
    全部 ``n`` 个样本；训练集为对应测试集的补集。
    """
    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence):
        raise ValueError("折划分必须是索引列表组成的列表")
    if len(folds) == 0:
        raise ValueError("折划分不能为空")

    tests: list[np.ndarray] = []
    for fold_no, values in enumerate(folds, start=1):
        idx = _fold_index_array(values, fold_no, n)
        for prev_no, prev in enumerate(tests, start=1):
            overlap = np.intersect1d(idx, prev)
            if overlap.size:
                raise ValueError(
                    f"第 {fold_no} 折与第 {prev_no} 折存在重复索引: "
                    f"{overlap[:5].tolist()}"
                )
        tests.append(idx)

    union = np.concatenate(tests)
    if union.size != n or np.unique(union).size != n:
        raise ValueError(
            f"测试集并集覆盖 {np.unique(union).size} 个样本，不等于样本数 {n}"
        )

    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, test), test) for test in tests]


def load_splits(data_dir=None, n=None):
    """读取课程固定的五折划分并校验，返回 ``[(train_idx, test_idx), ...]``。

    ``n`` 缺省时由数据集行数确定；``splits.json`` 中记录的 ``n`` 若存在也会一并核对。
    """
    path = resolve_data_dir(data_dir) / SPLITS_FILE
    if n is None:
        n = load_dataset(data_dir)[0].shape[0]
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if SPLITS_KEY not in payload:
        raise KeyError(f"{path} 缺少键: {SPLITS_KEY}")
    entry = payload[SPLITS_KEY]
    declared = entry.get("n")
    if declared is not None and int(declared) != int(n):
        raise ValueError(f"{path} 记录的样本数为 {declared}，数据实际为 {n}")
    return validate_splits(entry["folds"], int(n))


def build_pipeline(model, scale: bool = True, impute: bool = True) -> Pipeline:
    """构建统一预处理链：中位数填补 -> 标准化（可选）-> 模型。"""
    steps = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def classification_metrics(y_true, y_pred, y_score) -> dict:
    """分类指标：accuracy、正类 precision / recall / f1、以及连续分数 AUC。"""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_score)),
    }


def regression_metrics(y_true, y_pred) -> dict:
    """回归指标：R²、MAE、RMSE；``mse`` 仅供折间汇总 RMSE 使用。"""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "mse": mse,
    }


def decision_scores(pipe, X) -> np.ndarray:
    """返回分类器的连续分数，并确认数值越大越偏向标签 1。"""
    estimator = pipe.named_steps["model"] if isinstance(pipe, Pipeline) else pipe
    classes = np.asarray(getattr(estimator, "classes_", (0, 1))).ravel().tolist()
    if classes != [0, 1]:
        raise ValueError(f"预期二分类类别为 [0, 1]，实际为 {classes}")
    scores = np.asarray(pipe.decision_function(X), dtype=float).ravel()
    if scores.shape[0] != len(X):
        raise ValueError("连续分数数量与样本数不一致")
    return scores


def score_classification(pipe, X, y) -> dict:
    """在给定数据（训练折或测试折）上计算预测标签与连续分数指标。"""
    y_pred = pipe.predict(X)
    return classification_metrics(y, y_pred, decision_scores(pipe, X))


def score_regression(pipe, X, y) -> dict:
    """在给定数据（训练折或测试折）上计算回归指标，不截断、不取整。"""
    return regression_metrics(y, pipe.predict(X))


def per_class_metrics(y_true, y_pred) -> dict:
    """逐类 precision / recall / f1 / support，并给出敏感性与特异性。

    敏感性 = 正类（num > 0）的 recall；特异性 = 负类的 recall。
    """
    labels = [0, 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "negative": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "positive": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
        "sensitivity": float(recall[1]),
        "specificity": float(recall[0]),
    }


def confusion_matrix_counts(y_true, y_pred) -> list[list[int]]:
    """2×2 混淆矩阵：行是真实标签，列是预测标签，标签顺序 [0, 1]。"""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return [[int(v) for v in row] for row in matrix]


def tree_complexity(estimator) -> dict:
    """返回已拟合决策树的实际深度、叶节点数及叶内训练样本数（最小值/中位数）。"""
    tree = estimator.tree_
    leaves = tree.children_left == tree.children_right
    leaf_samples = np.asarray(tree.n_node_samples, dtype=float)[leaves]
    return {
        "depth": int(tree.max_depth),
        "leaves": int(leaves.sum()),
        "min_leaf_samples": int(leaf_samples.min()),
        "median_leaf_samples": float(np.median(leaf_samples)),
    }


def _oof_frame(te, fold_no, model_name, task, y_true, y_pred, y_score=None) -> pd.DataFrame:
    """构造折外预测表：行号、折号、模型名、真实标签、预测值与连续分数。"""
    scores = np.full(len(te), np.nan) if y_score is None else np.asarray(y_score, dtype=float)
    return pd.DataFrame(
        {
            "task": task,
            "row": np.asarray(te, dtype=int),
            "fold": fold_no,
            "model": model_name,
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
            "y_score": scores,
        }
    )


def _stack_oof(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """按原始行号拼接折外预测，保证输出顺序稳定可比。"""
    oof = pd.concat(parts, ignore_index=True)
    return oof.sort_values("row", kind="mergesort").reset_index(drop=True)


def cross_validate_classification(
    model_factory: Callable[[], object],
    X,
    y,
    folds,
    model_name: str,
    scale: bool = True,
    with_train: bool = False,
) -> dict:
    """逐折训练并评估分类器。

    返回 ``{"per_fold": [...], "summary": {...}, "pooled": {...}, "oof": DataFrame}``；
    ``summary`` 是逐折指标的等权平均，``pooled`` 是拼接折外预测后计算的整体指标。
    ``with_train=True`` 时，每折记录额外包含训练折上的同名指标（``"train"``）。
    """
    per_fold: list[dict] = []
    parts: list[pd.DataFrame] = []
    for fold_no, (tr, te) in enumerate(folds):
        pipe = build_pipeline(model_factory(), scale=scale)
        pipe.fit(X[tr], y[tr])
        y_pred = pipe.predict(X[te])
        y_score = decision_scores(pipe, X[te])
        metrics = classification_metrics(y[te], y_pred, y_score)
        metrics["fold"] = fold_no
        if with_train:
            metrics["train"] = score_classification(pipe, X[tr], y[tr])
        per_fold.append(metrics)
        parts.append(_oof_frame(te, fold_no, model_name, "cls", y[te], y_pred, y_score))

    oof = _stack_oof(parts)
    pooled = classification_metrics(
        oof["y_true"].to_numpy(), oof["y_pred"].to_numpy(), oof["y_score"].to_numpy()
    )
    summary = {
        metric: float(np.mean([fold[metric] for fold in per_fold]))
        for metric in CLS_METRICS
    }
    return {"per_fold": per_fold, "summary": summary, "pooled": pooled, "oof": oof}


def cross_validate_regression(
    model_factory: Callable[[], object],
    X,
    y,
    folds,
    model_name: str,
    scale: bool = True,
    with_train: bool = False,
    diagnose_tree: bool = False,
) -> dict:
    """逐折训练并评估回归器。

    汇总 RMSE 采用 ``sqrt(各折 MSE 的均值)``，与课程脚本口径一致；不是各折 RMSE 的均值。
    ``with_train=True`` 时每折记录额外包含训练折指标（``"train"``）；``diagnose_tree=True``
    时额外记录树结构诊断（``"complexity"``：实际深度、叶数、叶内样本数）。
    """
    per_fold: list[dict] = []
    parts: list[pd.DataFrame] = []
    for fold_no, (tr, te) in enumerate(folds):
        pipe = build_pipeline(model_factory(), scale=scale)
        pipe.fit(X[tr], y[tr])
        y_pred = pipe.predict(X[te])
        metrics = regression_metrics(y[te], y_pred)
        metrics["fold"] = fold_no
        if with_train:
            metrics["train"] = score_regression(pipe, X[tr], y[tr])
        if diagnose_tree:
            metrics["complexity"] = tree_complexity(pipe.named_steps["model"])
        per_fold.append(metrics)
        parts.append(_oof_frame(te, fold_no, model_name, "reg", y[te], y_pred))

    oof = _stack_oof(parts)
    pooled = regression_metrics(oof["y_true"].to_numpy(), oof["y_pred"].to_numpy())
    summary = {
        "r2": float(np.mean([fold["r2"] for fold in per_fold])),
        "mae": float(np.mean([fold["mae"] for fold in per_fold])),
        "rmse": float(math.sqrt(np.mean([fold["mse"] for fold in per_fold]))),
    }
    return {"per_fold": per_fold, "summary": summary, "pooled": pooled, "oof": oof}


def reference_classification(y, folds) -> dict:
    """朴素分类参考线：每折仅用训练标签确定多数类。

    硬标签取训练折的多数类，连续分数固定为训练折正类比例，评估协议与模型完全相同。
    """
    per_fold: list[dict] = []
    parts: list[pd.DataFrame] = []
    for fold_no, (tr, te) in enumerate(folds):
        pos_ratio = float(np.mean(y[tr]))
        label = int(pos_ratio > 0.5)
        y_pred = np.full(len(te), label, dtype=int)
        y_score = np.full(len(te), pos_ratio, dtype=float)
        metrics = classification_metrics(y[te], y_pred, y_score)
        metrics["fold"] = fold_no
        per_fold.append(metrics)
        parts.append(
            _oof_frame(te, fold_no, "reference/majority-class", "cls", y[te], y_pred, y_score)
        )

    oof = _stack_oof(parts)
    pooled = classification_metrics(
        oof["y_true"].to_numpy(), oof["y_pred"].to_numpy(), oof["y_score"].to_numpy()
    )
    summary = {
        metric: float(np.mean([fold[metric] for fold in per_fold]))
        for metric in CLS_METRICS
    }
    return {"per_fold": per_fold, "summary": summary, "pooled": pooled, "oof": oof}


def reference_regression(y, folds) -> dict:
    """朴素回归参考线：每折用训练折标签均值作常数预测，评估协议与模型完全相同。"""
    per_fold: list[dict] = []
    parts: list[pd.DataFrame] = []
    for fold_no, (tr, te) in enumerate(folds):
        train_mean = float(np.mean(y[tr]))
        y_pred = np.full(len(te), train_mean, dtype=float)
        metrics = regression_metrics(y[te], y_pred)
        metrics["fold"] = fold_no
        per_fold.append(metrics)
        parts.append(_oof_frame(te, fold_no, "reference/train-mean", "reg", y[te], y_pred))

    oof = _stack_oof(parts)
    pooled = regression_metrics(oof["y_true"].to_numpy(), oof["y_pred"].to_numpy())
    summary = {
        "r2": float(np.mean([fold["r2"] for fold in per_fold])),
        "mae": float(np.mean([fold["mae"] for fold in per_fold])),
        "rmse": float(math.sqrt(np.mean([fold["mse"] for fold in per_fold]))),
    }
    return {"per_fold": per_fold, "summary": summary, "pooled": pooled, "oof": oof}


def jsonable(value):
    """递归转换，使非有限浮点变为 ``None``，保证 ``json.dump(allow_nan=False)`` 可用。"""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def public_metrics(metrics: dict, names: Sequence[str]) -> dict:
    """只保留对外约定的指标名（例如丢弃内部使用的 ``mse``）。"""
    return {name: float(metrics[name]) for name in names}
