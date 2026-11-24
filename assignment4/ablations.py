"""Assignment 4 · Phase 3：4.5 四项消融与对照实验。

运行（两种均可，数据目录由脚本位置确定）：

    python assignment4/ablations.py
    cd assignment4 && python ablations.py

内容包括：① 删除 ``ca`` / ``thal`` 的特征消融；② 标准化与不标准化的 SVM 对照（固定
gamma 重扫 C）；③ 十次随机 80/20 划分与固定五折；④ 二次多项式 Ridge 的模型容量对照；
⑤ 岭回归改造为分类器（连续分数 AUC 与固定阈值）；⑥ R² / MAE 逆序与大误差贡献。

全特征对照、标准化分支的四点 C 扫描与 ``depth=3`` 的折外预测直接复用 ``results/phase2/``，
不重跑 Phase 1/2 主实验，也不覆盖其产物。产物写入 ``assignment4/results/phase3/``；
导入本模块不运行实验，Phase 4 的 ``main.py`` 可直接调用 :func:`run`。
"""

from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import classify  # noqa: E402  (须先修正 sys.path)
import common  # noqa: E402
import regress  # noqa: E402

PHASE2_DIR = SCRIPT_DIR / "results" / "phase2"
PHASE3_DIR = SCRIPT_DIR / "results" / "phase3"

ABLATE_FEATURES = ("ca", "thal")
C_GRID = classify.C_GRID
RBF_GAMMA = 0.01
SPLIT_SEEDS = tuple(range(10))
TEST_SIZE = 0.2
POLY_DEGREE = 2
POLY_ALPHAS = (10.0, 100.0, 1000.0)
THRESHOLDS = (0.3, 0.5, 0.7, 1.0)
LARGE_ERROR = 1.0

LINEAR_LABEL = "SVM linear C=1"
RBF_LABEL = "SVM rbf C=1 gamma=0.01"
TREE_LABEL = "max_depth=3"
DEPTH4_LABEL = "max_depth=4"
RIDGE_LABEL = "Ridge alpha=10"

EXPECTED_LINEAR = {"kernel": "linear", "C": 1.0}
EXPECTED_RBF = {"kernel": "rbf", "C": 1.0, "gamma": 0.01}
EXPECTED_TREE = {"max_depth": 3, "random_state": common.SEED}
EXPECTED_RIDGE_ALPHA = 10.0
TOL = 1e-12


def binary_fold_metrics(oof: pd.DataFrame, y_true_col: str = "y_cls", score_col=None, pred_col=None) -> dict:
    """按固定折分组计算二分类指标，再取折均值（不使用拼接后的整体口径）。"""
    per_fold = []
    for fold_no, group in oof.groupby("fold", sort=True):
        row = {"fold": int(fold_no), "n": int(len(group))}
        if score_col is not None:
            row["auc"] = float(roc_auc_score(group[y_true_col], group[score_col]))
        if pred_col is not None:
            row["accuracy"] = float(accuracy_score(group[y_true_col], group[pred_col]))
            row["f1"] = float(f1_score(group[y_true_col], group[pred_col], pos_label=1, zero_division=0))
        per_fold.append(row)

    keys = [key for key in per_fold[0] if key not in ("fold", "n")]
    summary = {key: float(np.mean([row[key] for row in per_fold])) for key in keys}
    return {"per_fold": per_fold, "summary": summary}


def load_ridge_oof(folds) -> pd.DataFrame:
    """复用 Phase 2 岭回归 alpha=10 的折外数值预测，并补上分类真值与连续分数。"""
    frame = pd.read_csv(PHASE2_DIR / "reg_oof_best.csv")
    ridge = frame.loc[frame["model"] == RIDGE_LABEL, ["fold", "row", "y_true", "y_pred"]].copy()
    assert_oof_covers(ridge, folds, f"{RIDGE_LABEL}（Phase 2 OOF）")
    ridge["y_cls"] = (ridge["y_true"] > 0).astype(int)
    ridge["y_score"] = ridge["y_pred"].astype(float)
    return ridge.sort_values("row", kind="mergesort").reset_index(drop=True)


def load_svm_oof(folds) -> dict:
    """复用 Phase 2 两个核最优配置的折外预测与连续分数。"""
    frame = pd.read_csv(PHASE2_DIR / "cls_oof_best.csv")
    out = {}
    for label in (LINEAR_LABEL, RBF_LABEL):
        sub = frame.loc[frame["model"] == label, ["fold", "row", "y_true", "y_pred", "y_score"]].copy()
        assert_oof_covers(sub, folds, f"{label}（Phase 2 OOF）")
        out[label] = sub.sort_values("row", kind="mergesort").reset_index(drop=True)
    return out


def threshold_scan(oof: pd.DataFrame, thresholds=THRESHOLDS) -> list[dict]:
    """把连续预测按固定阈值二值化，计算折均 accuracy / F1；属于探索性对照。"""
    rows = []
    for threshold in thresholds:
        frame = oof.copy()
        frame["y_pred_threshold"] = (frame["y_score"] >= float(threshold)).astype(int)
        result = binary_fold_metrics(frame, "y_cls", pred_col="y_pred_threshold")
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": result["summary"]["accuracy"],
                "f1": result["summary"]["f1"],
                "positive_rate": float(frame["y_pred_threshold"].mean()),
                "per_fold": result["per_fold"],
            }
        )
    return rows


def regression_as_classifier_study(config: dict, folds) -> dict:
    """4.5/4.6-3 回归模型转分类器：连续分数 AUC、阈值二值化，并与两个 SVM 比较。"""
    ridge = load_ridge_oof(folds)
    auc_result = binary_fold_metrics(ridge, "y_cls", score_col="y_score")
    pooled_auc = float(roc_auc_score(ridge["y_cls"], ridge["y_score"]))
    thresholds = threshold_scan(ridge)

    rows = [
        {
            "model": RIDGE_LABEL,
            "mode": "连续分数 AUC",
            "threshold": "",
            "auc": auc_result["summary"]["auc"],
            "accuracy": None,
            "f1": None,
            "note": "折均口径；与 SVM 使用同一批固定折",
        }
    ]
    for item in thresholds:
        rows.append(
            {
                "model": RIDGE_LABEL,
                "mode": "阈值二值化",
                "threshold": item["threshold"],
                "auc": None,
                "accuracy": item["accuracy"],
                "f1": item["f1"],
                "note": "探索性对照：阈值事后挑选，最佳成绩不是独立验证结果",
            }
        )

    per_fold_rows = [
        {
            "model": RIDGE_LABEL,
            "mode": "连续分数 AUC",
            "threshold": "",
            "fold": item["fold"],
            "auc": item["auc"],
            "accuracy": None,
            "f1": None,
        }
        for item in auc_result["per_fold"]
    ]
    for item in thresholds:
        for fold in item["per_fold"]:
            per_fold_rows.append(
                {
                    "model": RIDGE_LABEL,
                    "mode": "阈值二值化",
                    "threshold": item["threshold"],
                    "fold": fold["fold"],
                    "auc": None,
                    "accuracy": fold["accuracy"],
                    "f1": fold["f1"],
                }
            )

    svm_payload = {}
    for label, oof in load_svm_oof(folds).items():
        result = binary_fold_metrics(oof, "y_true", score_col="y_score", pred_col="y_pred")
        expected = _config_summary(config, "cls", "linear" if label == LINEAR_LABEL else "rbf")
        for metric in ("accuracy", "f1", "auc"):
            _assert_close(f"{label}.{metric}（Phase 2 OOF 重算）", result["summary"][metric], expected[metric])
        svm_payload[label] = result["summary"]
        rows.append(
            {
                "model": label,
                "mode": "分类器（连续分数 AUC + 硬标签）",
                "threshold": "",
                "auc": result["summary"]["auc"],
                "accuracy": result["summary"]["accuracy"],
                "f1": result["summary"]["f1"],
                "note": "Phase 2 折均值复算",
            }
        )
        for fold in result["per_fold"]:
            per_fold_rows.append(
                {
                    "model": label,
                    "mode": "分类器",
                    "threshold": "",
                    "fold": fold["fold"],
                    "auc": fold["auc"],
                    "accuracy": fold["accuracy"],
                    "f1": fold["f1"],
                }
            )

    table = pd.DataFrame(rows)
    linear_auc = svm_payload[LINEAR_LABEL]["auc"]
    payload = {
        "ridge_fold_mean_auc": auc_result["summary"]["auc"],
        "ridge_pooled_oof_auc": pooled_auc,
        "ridge_thresholds": [
            {key: item[key] for key in ("threshold", "accuracy", "f1", "positive_rate")} | {"per_fold": item["per_fold"]}
            for item in thresholds
        ],
        "svm": svm_payload,
        "delta_auc_vs_linear_svm": auc_result["summary"]["auc"] - linear_auc,
        "delta_auc_vs_rbf_svm": auc_result["summary"]["auc"] - svm_payload[RBF_LABEL]["auc"],
        "delta_accuracy": {
            f"{item['threshold']:g}": item["accuracy"] - svm_payload[LINEAR_LABEL]["accuracy"] for item in thresholds
        },
        "delta_f1": {
            f"{item['threshold']:g}": item["f1"] - svm_payload[LINEAR_LABEL]["f1"] for item in thresholds
        },
        "best_threshold_by_accuracy": max(thresholds, key=lambda item: item["accuracy"])["threshold"],
    }

    oof_out = ridge[["row", "fold", "y_true", "y_cls", "y_score"]].rename(columns={"y_true": "y_true_num"}).copy()
    for threshold in THRESHOLDS:
        oof_out[f"pred_{threshold:g}"] = (oof_out["y_score"] >= float(threshold)).astype(int)
    return {
        "table": table,
        "per_fold": pd.DataFrame(per_fold_rows),
        "payload": payload,
        "oof": oof_out,
    }


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(common.jsonable(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")


def _assert_close(label: str, value, expected, tol: float = TOL) -> None:
    if not np.isclose(float(value), float(expected), rtol=0.0, atol=tol):
        raise ValueError(f"{label} 与已验收值不一致：实际 {value!r}，预期 {expected!r}")


def _assert_params(label: str, actual: dict, expected: dict) -> None:
    """校验 summary 中保存的模型参数与 Phase 2 已验收的取值一致。"""
    if set(actual) != set(expected):
        raise ValueError(f"{label} 参数键不一致：实际 {sorted(actual)}，预期 {sorted(expected)}")
    for key, expected_value in expected.items():
        if isinstance(expected_value, str):
            if actual[key] != expected_value:
                raise ValueError(
                    f"{label} 参数 {key} 不一致：实际 {actual[key]!r}，预期 {expected_value!r}"
                )
        else:
            _assert_close(f"{label} 参数 {key}", actual[key], expected_value)


def load_phase2_config() -> dict:
    """读取 Phase 2 summary 中已验收的参数与指标，并校验与 PLAN 约定的固定取值一致。

    参数取自 JSON 的 ``params`` / ``alpha`` 字段，不从展示文字或 CSV 标签中解析。
    """
    cls = _load_json(PHASE2_DIR / "cls_summary.json")
    reg = _load_json(PHASE2_DIR / "regress_summary.json")

    _assert_params("cls_summary.best.linear", cls["best"]["linear"]["params"], EXPECTED_LINEAR)
    _assert_params("cls_summary.best.rbf", cls["best"]["rbf"]["params"], EXPECTED_RBF)
    _assert_params("regress_summary.tree_depth.best", reg["tree_depth"]["best"]["params"], EXPECTED_TREE)
    _assert_close("regress_summary.ridge.best.alpha", reg["ridge"]["best"]["alpha"], EXPECTED_RIDGE_ALPHA)

    return {
        "cls_summary": cls,
        "regress_summary": reg,
        "linear": {"params": EXPECTED_LINEAR, "summary": cls["best"]["linear"]["summary"]},
        "rbf": {"params": EXPECTED_RBF, "summary": cls["best"]["rbf"]["summary"]},
        "tree": {"params": EXPECTED_TREE, "summary": reg["tree_depth"]["best"]["summary"]},
        "ridge": {"alpha": EXPECTED_RIDGE_ALPHA, "summary": reg["ridge"]["best"]["summary"]},
        "chosen_classifier": cls["chosen"]["label"],
    }


def _config_summary(config: dict, task: str, key: str) -> dict:
    """按任务取出 summary JSON 中对应模型已验收的折叠平均指标。"""
    if task == "cls":
        return config["cls_summary"]["best"][key]["summary"]
    return config["regress_summary"][key]["best"]["summary"]


def assert_oof_covers(oof: pd.DataFrame, folds, name: str) -> None:
    """校验折外预测每个真实行号恰好出现一次，且折号与课程固定测试折一一对应。"""
    total = sum(len(test) for _train, test in folds)
    rows = np.sort(oof["row"].to_numpy(dtype=int))
    if len(oof) != total or not np.array_equal(rows, np.arange(total)):
        raise ValueError(f"{name} 的折外预测未覆盖全部 {total} 行（实际 {len(oof)} 行）")
    for fold_no, (_train, test) in enumerate(folds):
        got = set(int(v) for v in oof.loc[oof["fold"] == fold_no, "row"])
        if got != set(int(v) for v in test):
            raise ValueError(f"{name} 第 {fold_no} 折的行号与固定测试折不一致")


def scan_c(X, y, folds, kernel: str, c_values, gamma, scale: bool) -> list[dict]:
    """在给定 C 网格上做固定五折扫描，并记录是否出现未收敛告警。"""
    candidates = []
    for order, c_value in enumerate(c_values):
        params = {"kernel": kernel, "C": float(c_value)}
        if gamma is not None:
            params["gamma"] = float(gamma)
        label = classify.candidate_label(kernel, c_value, gamma)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = common.cross_validate_classification(
                lambda p=params: SVC(**p), X, y, folds, label, scale=scale, with_train=True
            )
        non_converged = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        candidates.append(
            {
                "order": order,
                "kernel": kernel,
                "C": float(c_value),
                "gamma": gamma,
                "label": label,
                "summary": result["summary"],
                "train_auc": float(np.mean([fold["train"]["auc"] for fold in result["per_fold"]])),
                "converged": not non_converged,
                "warnings": [str(w.message) for w in non_converged],
                "per_fold": result["per_fold"],
                "oof": result["oof"],
            }
        )
    return candidates


def _phase2_scaled_candidates(kernel: str) -> list[dict]:
    """复用 Phase 2 同配置的标准化 C 扫描结果（线性核 4 点、RBF 固定 gamma=0.01 的 4 点）。"""
    if kernel == "linear":
        frame = pd.read_csv(PHASE2_DIR / "cls_candidates_linear.csv")
        gammas = [None] * len(frame)
    else:
        raw = pd.read_csv(PHASE2_DIR / "cls_candidates_rbf.csv")
        frame = raw.loc[raw["gamma"].astype(str) == "0.01"].reset_index(drop=True)
        gammas = [RBF_GAMMA] * len(frame)
    frame = frame.sort_values("C", kind="mergesort").reset_index(drop=True)

    candidates = []
    for order, (row, gamma) in enumerate(zip(frame.itertuples(index=False), gammas)):
        candidates.append(
            {
                "order": order,
                "kernel": kernel,
                "C": float(row.C),
                "gamma": gamma,
                "label": row.label,
                "summary": {metric: float(getattr(row, metric)) for metric in common.CLS_METRICS},
                "train_auc": float(row.train_auc),
                "converged": True,
                "warnings": [],
            }
        )
    return candidates


def _phase2_per_fold_frame() -> pd.DataFrame:
    """Phase 2 分类候选的逐折指标表（用于标准化分支的逐折记录）。"""
    return pd.read_csv(PHASE2_DIR / "cls_candidates_per_fold.csv")


def standardization_study(X, y, folds) -> dict:
    """4.5-2 标准化对照：两核都比较标准化与不标准化，RBF 的 gamma 始终固定 0.01。"""
    rows, payload, per_fold_rows = [], {}, []
    phase2_per_fold = _phase2_per_fold_frame()
    for kernel in ("linear", "rbf"):
        gamma = None if kernel == "linear" else RBF_GAMMA
        scaled = _phase2_scaled_candidates(kernel)
        unscaled = scan_c(X, y, folds, kernel, C_GRID, gamma, scale=False)
        best_by_setting = {}
        for preprocessing, candidates, source in (
            ("标准化", scaled, "results/phase2"),
            ("不标准化", unscaled, "results/phase3（新跑）"),
        ):
            best = classify.select_best(candidates)
            best_by_setting[preprocessing] = best
            for cand in candidates:
                rows.append(
                    {
                        "kernel": kernel,
                        "preprocessing": preprocessing,
                        "C": cand["C"],
                        "gamma": "" if cand["gamma"] is None else f"{cand['gamma']:g}",
                        **{metric: float(cand["summary"][metric]) for metric in common.CLS_METRICS},
                        "train_auc": float(cand["train_auc"]),
                        "auc_gap": float(cand["train_auc"]) - float(cand["summary"]["auc"]),
                        "converged": bool(cand["converged"]),
                        "is_best": bool(cand is best),
                        "source": source,
                    }
                )
                gamma_text = "" if cand["gamma"] is None else f"{cand['gamma']:g}"
                if source == "results/phase2":
                    group = phase2_per_fold.loc[
                        phase2_per_fold["label"] == cand["label"]
                    ].sort_values("fold", kind="mergesort")
                    if group["fold"].tolist() != [0, 1, 2, 3, 4]:
                        raise ValueError(f"{cand['label']} 的 Phase 2 逐折记录不完整")
                    fold_records = [
                        (
                            int(item.fold),
                            {metric: float(getattr(item, metric)) for metric in common.CLS_METRICS},
                            float(item.train_auc),
                        )
                        for item in group.itertuples(index=False)
                    ]
                else:
                    fold_records = [
                        (
                            int(fold["fold"]),
                            {metric: float(fold[metric]) for metric in common.CLS_METRICS},
                            float(fold["train"]["auc"]),
                        )
                        for fold in cand["per_fold"]
                    ]
                for fold_no, values, train_auc in fold_records:
                    per_fold_rows.append(
                        {
                            "kernel": kernel,
                            "preprocessing": preprocessing,
                            "C": cand["C"],
                            "gamma": gamma_text,
                            "fold": fold_no,
                            **values,
                            "train_auc": train_auc,
                            "source": source,
                        }
                    )
                for metric in common.CLS_METRICS:
                    _assert_close(
                        f"{kernel}/{preprocessing}/C={cand['C']:g}.{metric}（逐折重算折均值）",
                        float(np.mean([values[metric] for _fold_no, values, _train in fold_records])),
                        cand["summary"][metric],
                    )

        scaled_best = best_by_setting["标准化"]
        unscaled_best = best_by_setting["不标准化"]
        by_c = []
        for scaled_cand, unscaled_cand in zip(scaled, unscaled):
            if not np.isclose(scaled_cand["C"], unscaled_cand["C"]):
                raise ValueError(f"{kernel} 两种预处理的 C 网格未对齐")
            by_c.append(
                {
                    "C": float(scaled_cand["C"]),
                    "scaled_auc": float(scaled_cand["summary"]["auc"]),
                    "unscaled_auc": float(unscaled_cand["summary"]["auc"]),
                    "delta_auc": float(unscaled_cand["summary"]["auc"]) - float(scaled_cand["summary"]["auc"]),
                    "scaled_accuracy": float(scaled_cand["summary"]["accuracy"]),
                    "unscaled_accuracy": float(unscaled_cand["summary"]["accuracy"]),
                }
            )
        payload[kernel] = {
            "gamma": gamma,
            "scaled_best": {
                "C": float(scaled_best["C"]),
                "summary": {metric: float(scaled_best["summary"][metric]) for metric in common.CLS_METRICS},
            },
            "unscaled_best": {
                "C": float(unscaled_best["C"]),
                "summary": {metric: float(unscaled_best["summary"][metric]) for metric in common.CLS_METRICS},
            },
            "best_c_drifted": bool(not np.isclose(scaled_best["C"], unscaled_best["C"])),
            "delta_auc_best": float(unscaled_best["summary"]["auc"]) - float(scaled_best["summary"]["auc"]),
            "non_converged": [cand["label"] for cand in unscaled if not cand["converged"]],
            "per_c": by_c,
        }
        if not all(cand["converged"] for cand in unscaled):
            payload[kernel]["caveat"] = "存在未收敛候选：其数值不能当作有效最优结果"
    return {
        "table": pd.DataFrame(rows),
        "per_fold": pd.DataFrame(per_fold_rows),
        "payload": payload,
    }


def drop_features(X, feature_names, drop=ABLATE_FEATURES):
    """按名称删除特征列，保留其余列与全部行；返回 ``(X_reduced, names_reduced)``。"""
    names = list(feature_names)
    missing = [name for name in drop if name not in names]
    if missing:
        raise KeyError(f"特征列表中不存在要删除的列: {missing}")
    dropped = set(drop)
    keep = [index for index, name in enumerate(names) if name not in dropped]
    return np.array(X[:, keep], dtype=float, copy=True), [names[index] for index in keep]


def single_split_study(X, y, folds, fold_mean: dict, seeds=SPLIT_SEEDS) -> dict:
    """4.5-3 单次划分与固定五折：种子 0–9 各做一次 80/20 划分（不分层）的回归树。"""
    rows = []
    n = X.shape[0]
    for seed in seeds:
        train_idx, test_idx = train_test_split(
            np.arange(n), test_size=TEST_SIZE, random_state=seed, shuffle=True
        )
        pipe = common.build_pipeline(
            DecisionTreeRegressor(max_depth=3, random_state=common.SEED), scale=False
        )
        pipe.fit(X[train_idx], y[train_idx])
        metrics = common.regression_metrics(y[test_idx], pipe.predict(X[test_idx]))
        rows.append(
            {
                "seed": int(seed),
                "n_train": int(train_idx.size),
                "n_test": int(test_idx.size),
                "test_positive_ratio": float(np.mean(y[test_idx] > 0)),
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mse": metrics["mse"],
            }
        )

    frame = pd.DataFrame(rows)
    values = frame["r2"].to_numpy(dtype=float)
    payload = {
        "seeds": [int(seed) for seed in seeds],
        "test_size": TEST_SIZE,
        "stratified": False,
        "r2_min": float(values.min()),
        "r2_max": float(values.max()),
        "r2_mean": float(values.mean()),
        "r2_std_ddof0": float(values.std(ddof=0)),
        "r2_spread": float(values.max() - values.min()),
        "fold_mean_r2": float(fold_mean["r2"]),
        "fold_mean_mae": float(fold_mean["mae"]),
        "delta_fold_mean_vs_single_mean": float(fold_mean["r2"]) - float(values.mean()),
        "n_splits_below_fold_mean": int((values < float(fold_mean["r2"])).sum()),
        "note": "标准差按 ddof=0；十次随机划分的波动不是严格的置信区间",
    }
    return {"table": frame, "payload": payload}


def poly_pipeline(alpha: float) -> Pipeline:
    """二次多项式 Ridge：中位数填补 → 二次展开 → 标准化 → Ridge（全部在折内拟合）。"""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=float(alpha))),
        ]
    )


def cross_validate_regression_pipeline(factory, X, y, folds, model_name: str) -> dict:
    """逐折训练任意回归 Pipeline（用于多项式特征），口径与 ``common`` 的回归 CV 一致。"""
    per_fold, parts = [], []
    for fold_no, (train, test) in enumerate(folds):
        pipe = factory()
        pipe.fit(X[train], y[train])
        pred = pipe.predict(X[test])
        metrics = common.regression_metrics(y[test], pred)
        metrics["fold"] = fold_no
        metrics["train"] = common.regression_metrics(y[train], pipe.predict(X[train]))
        per_fold.append(metrics)
        parts.append(
            pd.DataFrame(
                {
                    "task": "reg",
                    "row": np.asarray(test, dtype=int),
                    "fold": fold_no,
                    "model": model_name,
                    "y_true": np.asarray(y[test], dtype=float),
                    "y_pred": np.asarray(pred, dtype=float),
                    "y_score": np.nan,
                }
            )
        )

    oof = pd.concat(parts, ignore_index=True).sort_values("row", kind="mergesort").reset_index(drop=True)
    summary = {
        "r2": float(np.mean([fold["r2"] for fold in per_fold])),
        "mae": float(np.mean([fold["mae"] for fold in per_fold])),
        "rmse": float(np.sqrt(np.mean([fold["mse"] for fold in per_fold]))),
    }
    return {"per_fold": per_fold, "summary": summary, "oof": oof}


def _train_summary(per_fold) -> dict:
    """训练折指标的折均值（RMSE 与汇总口径一致：各折 MSE 均值再开根号）。"""
    return {
        "r2": float(np.mean([fold["train"]["r2"] for fold in per_fold])),
        "mae": float(np.mean([fold["train"]["mae"] for fold in per_fold])),
        "rmse": float(np.sqrt(np.mean([fold["train"]["mse"] for fold in per_fold]))),
    }


def _degree1_rows(alphas) -> list[dict]:
    """复用 Phase 2 的一次特征 Ridge 结果（候选表 + 逐折表），并核对两者一致。"""
    candidates = pd.read_csv(PHASE2_DIR / "reg_ridge_candidates.csv")
    per_fold = pd.read_csv(PHASE2_DIR / "reg_ridge_per_fold.csv")
    rows = []
    for alpha in alphas:
        cand = candidates.loc[np.isclose(candidates["alpha"], alpha)]
        group = per_fold.loc[np.isclose(per_fold["alpha"], alpha)]
        if len(cand) != 1 or len(group) != 5:
            raise ValueError(
                f"Phase 2 中 alpha={alpha:g} 的记录不完整（候选 {len(cand)} 行、逐折 {len(group)} 行）"
            )
        cand = cand.iloc[0]
        recomputed = {
            "r2": float(group["r2"].mean()),
            "mae": float(group["mae"].mean()),
            "rmse": float(np.sqrt(group["mse"].mean())),
        }
        for metric, value in recomputed.items():
            _assert_close(f"Ridge alpha={alpha:g}.{metric}（逐折表重算）", value, cand[metric])
        train_r2 = float(group["train_r2"].mean())
        _assert_close(f"Ridge alpha={alpha:g}.train_r2（候选表）", train_r2, cand["train_r2"])
        rows.append(
            {
                "capacity": 1,
                "n_features": 13,
                "alpha": float(alpha),
                "r2": float(cand["r2"]),
                "mae": float(cand["mae"]),
                "rmse": float(cand["rmse"]),
                "train_r2": train_r2,
                "train_mae": float(group["train_mae"].mean()),
                "train_rmse": float(np.sqrt(group["train_mse"].mean())),
                "source": "results/phase2/reg_ridge_candidates.csv + reg_ridge_per_fold.csv",
            }
        )
    return rows


def _degree1_per_fold(alphas) -> list[dict]:
    """Phase 2 一次特征 Ridge 的逐折指标（含 mse，供重算汇总 RMSE）。"""
    per_fold = pd.read_csv(PHASE2_DIR / "reg_ridge_per_fold.csv")
    rows = []
    for alpha in alphas:
        group = per_fold.loc[np.isclose(per_fold["alpha"], alpha)].sort_values("fold", kind="mergesort")
        if group["fold"].tolist() != [0, 1, 2, 3, 4]:
            raise ValueError(f"Phase 2 中 alpha={alpha:g} 的逐折记录不完整")
        for item in group.itertuples(index=False):
            rows.append(
                {
                    "capacity": 1,
                    "n_features": 13,
                    "alpha": float(alpha),
                    "fold": int(item.fold),
                    "r2": float(item.r2),
                    "mae": float(item.mae),
                    "rmse": float(item.rmse),
                    "mse": float(item.mse),
                    "train_r2": float(item.train_r2),
                    "train_mae": float(item.train_mae),
                    "train_rmse": float(item.train_rmse),
                    "train_mse": float(item.train_mse),
                    "source": "results/phase2/reg_ridge_per_fold.csv",
                }
            )
    return rows


def capacity_study(X, y, folds, n_features_full: int) -> dict:
    """4.5-4 模型容量对照：二次多项式 Ridge（alpha 10/100/1000）vs 一次特征 Ridge。"""
    rows, results = _degree1_rows(POLY_ALPHAS), {}
    per_fold_rows = _degree1_per_fold(POLY_ALPHAS)
    for alpha in POLY_ALPHAS:
        res = cross_validate_regression_pipeline(
            lambda a=alpha: poly_pipeline(a), X, y, folds, f"Ridge(poly2) alpha={alpha:g}"
        )
        assert_oof_covers(res["oof"], folds, f"poly alpha={alpha:g}")
        results[float(alpha)] = res
        train = _train_summary(res["per_fold"])
        for metric in ("r2", "mae"):
            _assert_close(
                f"poly alpha={alpha:g}.{metric}（逐折重算折均值）",
                float(np.mean([fold[metric] for fold in res["per_fold"]])),
                res["summary"][metric],
            )
        _assert_close(
            f"poly alpha={alpha:g}.rmse（逐折 MSE 重算）",
            float(np.sqrt(np.mean([fold["mse"] for fold in res["per_fold"]]))),
            res["summary"]["rmse"],
        )
        for fold in res["per_fold"]:
            per_fold_rows.append(
                {
                    "capacity": POLY_DEGREE,
                    "n_features": None,
                    "alpha": float(alpha),
                    "fold": int(fold["fold"]),
                    "r2": float(fold["r2"]),
                    "mae": float(fold["mae"]),
                    "rmse": float(fold["rmse"]),
                    "mse": float(fold["mse"]),
                    "train_r2": float(fold["train"]["r2"]),
                    "train_mae": float(fold["train"]["mae"]),
                    "train_rmse": float(fold["train"]["rmse"]),
                    "train_mse": float(fold["train"]["mse"]),
                    "source": "results/phase3（新跑）",
                }
            )
        rows.append(
            {
                "capacity": POLY_DEGREE,
                "n_features": None,
                "alpha": float(alpha),
                "r2": res["summary"]["r2"],
                "mae": res["summary"]["mae"],
                "rmse": res["summary"]["rmse"],
                "train_r2": train["r2"],
                "train_mae": train["mae"],
                "train_rmse": train["rmse"],
                "source": "results/phase3（新跑）",
            }
        )

    probe = poly_pipeline(POLY_ALPHAS[0])
    probe.fit(X[folds[0][0]], y[folds[0][0]])
    n_features_poly = int(probe.named_steps["poly"].n_output_features_)
    expected_poly = n_features_full + n_features_full * (n_features_full + 1) // 2
    if n_features_poly != expected_poly:
        raise ValueError(f"二次展开得到 {n_features_poly} 个特征，预期 {expected_poly}")

    frame = pd.DataFrame(rows)
    frame["n_features"] = frame["n_features"].fillna(n_features_poly).astype(int)
    frame["r2_gap"] = frame["train_r2"] - frame["r2"]
    frame["mae_gap"] = frame["train_mae"] - frame["mae"]

    per_fold_frame = pd.DataFrame(per_fold_rows)
    per_fold_frame["n_features"] = per_fold_frame["n_features"].fillna(n_features_poly).astype(int)
    for (capacity, alpha), group in per_fold_frame.groupby(["capacity", "alpha"]):
        row = frame.loc[
            (frame["capacity"] == capacity) & np.isclose(frame["alpha"], alpha)
        ].iloc[0]
        for metric in ("r2", "mae"):
            _assert_close(
                f"capacity={capacity}/alpha={alpha:g}.{metric}（逐折重算）",
                float(group[metric].mean()),
                row[metric],
            )
        _assert_close(
            f"capacity={capacity}/alpha={alpha:g}.rmse（逐折 MSE 重算）",
            float(np.sqrt(group["mse"].mean())),
            row["rmse"],
        )

    def best_of(capacity: int) -> dict:
        subset = frame.loc[frame["capacity"] == capacity]
        return regress.select_prefer_larger(
            [
                {"order": order, "alpha": float(row.alpha), "summary": {"r2": float(row.r2)}}
                for order, row in enumerate(subset.itertuples(index=False))
            ]
        )

    best_linear = best_of(1)
    best_poly = best_of(POLY_DEGREE)
    same_alpha = []
    for alpha in POLY_ALPHAS:
        linear_row = frame.loc[(frame["capacity"] == 1) & np.isclose(frame["alpha"], alpha)].iloc[0]
        poly_row = frame.loc[(frame["capacity"] == POLY_DEGREE) & np.isclose(frame["alpha"], alpha)].iloc[0]
        same_alpha.append(
            {
                "alpha": float(alpha),
                "r2_degree1": float(linear_row["r2"]),
                "r2_degree2": float(poly_row["r2"]),
                "delta_r2": float(poly_row["r2"] - linear_row["r2"]),
                "delta_mae": float(poly_row["mae"] - linear_row["mae"]),
                "delta_rmse": float(poly_row["rmse"] - linear_row["rmse"]),
            }
        )

    def summary_at(capacity: int, alpha: float) -> dict:
        row = frame.loc[(frame["capacity"] == capacity) & np.isclose(frame["alpha"], alpha)].iloc[0]
        return {metric: float(row[metric]) for metric in (*common.REG_METRICS, "train_r2")}

    payload = {
        "n_features_degree1": int(n_features_full),
        "n_features_degree2": n_features_poly,
        "alphas": [float(alpha) for alpha in POLY_ALPHAS],
        "selection_rule": "同一容量内按折均 R² 选 alpha；1e-12 内平局取较大 alpha（与 Phase 2 岭回归规则一致）",
        "best_degree1": {"alpha": float(best_linear["alpha"]), "summary": summary_at(1, float(best_linear["alpha"]))},
        "best_degree2": {
            "alpha": float(best_poly["alpha"]),
            "summary": summary_at(POLY_DEGREE, float(best_poly["alpha"])),
        },
        "same_alpha": same_alpha,
    }
    return {
        "table": frame,
        "per_fold": per_fold_frame,
        "payload": payload,
        "best_poly_oof": results[float(best_poly["alpha"])]["oof"],
        "best_poly_alpha": float(best_poly["alpha"]),
    }


def depth_ranking() -> dict:
    """按 R² 与 MAE 分别对 Phase 2 深度扫描表排序，找出排序冲突。"""
    frame = pd.read_csv(PHASE2_DIR / "reg_depth_candidates.csv")
    table = frame[["label", "max_depth", "r2", "mae", "rmse", "train_r2", "leaves", "depth"]].copy()
    table["rank_r2"] = table["r2"].rank(ascending=False, method="min").astype(int)
    table["rank_mae"] = table["mae"].rank(ascending=True, method="min").astype(int)
    table["rank_delta"] = table["rank_r2"] - table["rank_mae"]

    records = table.to_dict("records")
    conflicts = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            first, second = records[i], records[j]
            sign_r2 = np.sign(first["r2"] - second["r2"])
            sign_mae = np.sign(first["mae"] - second["mae"])
            if sign_r2 * sign_mae > 0:
                conflicts.append(
                    {
                        "label_a": first["label"],
                        "label_b": second["label"],
                        "r2_a": first["r2"],
                        "r2_b": second["r2"],
                        "mae_a": first["mae"],
                        "mae_b": second["mae"],
                    }
                )

    selected = table.loc[table["max_depth"].isin([3, 4])]
    return {
        "table": table,
        "payload": {
            "source": "results/phase2/reg_depth_candidates.csv",
            "n_candidates": int(len(table)),
            "n_conflicting_pairs": len(conflicts),
            "conflicts": conflicts,
            "depth3_vs_depth4": selected[
                ["label", "r2", "mae", "rmse", "train_r2", "rank_r2", "rank_mae"]
            ].to_dict("records"),
            "best_by_r2": table.loc[table["r2"].idxmax(), "label"],
            "best_by_mae": table.loc[table["mae"].idxmin(), "label"],
        },
    }


def error_contribution(y_true, y_pred, threshold: float = LARGE_ERROR) -> dict:
    """统计绝对误差超过阈值的样本数，及其对平方误差 / 绝对误差的贡献比例。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("真实值与预测值长度不一致")
    residual = y_pred - y_true
    abs_error = np.abs(residual)
    sq_error = residual**2
    mask = abs_error > float(threshold)
    total_sq = float(sq_error.sum())
    total_abs = float(abs_error.sum())
    large_abs = float(abs_error[mask].sum())
    large_sq = float(sq_error[mask].sum())
    return {
        "n": int(y_true.size),
        "n_large": int(mask.sum()),
        "share_large": float(mask.mean()),
        "sse_total": total_sq,
        "sse_large": large_sq,
        "sse_share": float(large_sq / total_sq) if total_sq else 0.0,
        "sae_total": total_abs,
        "sae_large": large_abs,
        "sae_share": float(large_abs / total_abs) if total_abs else 0.0,
        "max_abs_error": float(abs_error.max()),
        "threshold": float(threshold),
    }


def depth_error_study(X, y, folds) -> dict:
    """复核 depth=3/4 的指标逆序，并统计大误差样本对平方误差 / 绝对误差的贡献。"""
    phase2 = pd.read_csv(PHASE2_DIR / "reg_oof_best.csv")
    depth3 = phase2.loc[phase2["model"] == TREE_LABEL, ["fold", "row", "y_true", "y_pred"]].copy()
    depth3["model"] = TREE_LABEL
    assert_oof_covers(depth3, folds, f"{TREE_LABEL}（Phase 2 OOF）")

    depth4 = common.cross_validate_regression(
        lambda: DecisionTreeRegressor(max_depth=4, random_state=common.SEED),
        X,
        y,
        folds,
        DEPTH4_LABEL,
        scale=False,
    )
    assert_oof_covers(depth4["oof"], folds, f"{DEPTH4_LABEL}（本阶段新跑）")

    candidates = pd.read_csv(PHASE2_DIR / "reg_depth_candidates.csv")

    def phase2_fold_mean(depth_value: int) -> dict:
        row = candidates.loc[candidates["max_depth"] == depth_value]
        if len(row) != 1:
            raise ValueError(f"Phase 2 深度表缺少 max_depth={depth_value}")
        return {metric: float(row.iloc[0][metric]) for metric in common.REG_METRICS}

    checked = {TREE_LABEL: phase2_fold_mean(3), DEPTH4_LABEL: phase2_fold_mean(4)}
    for metric in common.REG_METRICS:
        _assert_close(
            f"{DEPTH4_LABEL}.{metric}（本阶段新跑与 Phase 2 深度表）",
            depth4["summary"][metric],
            checked[DEPTH4_LABEL][metric],
        )

    def oof_fold_mean(oof: pd.DataFrame, metric: str) -> float:
        values = []
        for _fold_no, group in oof.groupby("fold", sort=True):
            fold_metrics = common.regression_metrics(
                group["y_true"].to_numpy(dtype=float), group["y_pred"].to_numpy(dtype=float)
            )
            values.append(fold_metrics[metric] if metric != "rmse" else fold_metrics["mse"])
        return float(np.mean(values)) if metric != "rmse" else float(np.sqrt(np.mean(values)))

    parts, rows = [], []
    for label, oof in ((TREE_LABEL, depth3), (DEPTH4_LABEL, depth4["oof"])):
        for metric in ("r2", "mae", "rmse"):
            _assert_close(
                f"{label}.{metric}（OOF 折均重算）", oof_fold_mean(oof, metric), checked[label][metric]
            )
        stats = error_contribution(oof["y_true"], oof["y_pred"])
        rows.append(
            {
                "model": label,
                "fold_mean_r2": checked[label]["r2"],
                "pooled_r2": float(r2_score(oof["y_true"], oof["y_pred"])),
                "fold_mean_mae": checked[label]["mae"],
                "pooled_mae": float(np.mean(np.abs(oof["y_pred"] - oof["y_true"]))),
                **stats,
            }
        )
        frame = oof.copy()
        residual = frame["y_pred"] - frame["y_true"]
        frame["abs_error"] = np.abs(residual)
        frame["sq_error"] = residual**2
        frame["large_error"] = frame["abs_error"] > LARGE_ERROR
        parts.append(frame[["model", "fold", "row", "y_true", "y_pred", "abs_error", "sq_error", "large_error"]])

    table = pd.DataFrame(rows)
    depth3_with_error = depth3.assign(abs_error=np.abs(depth3["y_pred"] - depth3["y_true"]))
    worst = depth3_with_error.loc[depth3_with_error["abs_error"].idxmax()]
    payload = {
        "threshold": LARGE_ERROR,
        "models": {row["model"]: {key: row[key] for key in table.columns if key != "model"} for _, row in table.iterrows()},
        "delta_fold_mean_r2": float(checked[TREE_LABEL]["r2"] - checked[DEPTH4_LABEL]["r2"]),
        "delta_fold_mean_mae": float(checked[TREE_LABEL]["mae"] - checked[DEPTH4_LABEL]["mae"]),
        "delta_pooled_r2": float(table.loc[0, "pooled_r2"] - table.loc[1, "pooled_r2"]),
        "depth3_worst_sample": {
            "row": int(worst["row"]),
            "fold": int(worst["fold"]),
            "y_true": float(worst["y_true"]),
            "y_pred": float(worst["y_pred"]),
            "abs_error": float(worst["abs_error"]),
        },
        "note": "误差贡献基于拼接 OOF（303 行）的总体误差，与折均 R² 口径不同",
    }
    return {"table": table, "oof": pd.concat(parts, ignore_index=True), "payload": payload}


def fixed_model_specs() -> dict:
    """Phase 2 已选定的四个固定配置（不重新调参），用于特征消融。"""
    return {
        LINEAR_LABEL: {"task": "cls", "scale": True, "factory": lambda: SVC(kernel="linear", C=1.0)},
        RBF_LABEL: {"task": "cls", "scale": True, "factory": lambda: SVC(kernel="rbf", C=1.0, gamma=0.01)},
        TREE_LABEL: {
            "task": "reg",
            "scale": False,
            "factory": lambda: DecisionTreeRegressor(max_depth=3, random_state=common.SEED),
        },
        RIDGE_LABEL: {"task": "reg", "scale": True, "factory": lambda: Ridge(alpha=10.0)},
    }


def _cross_validate(spec: dict, X, y_cls, y_reg, folds, model_name: str) -> dict:
    """按 spec 的任务类型调用 ``common`` 中的逐折交叉验证，共用折内 Pipeline 协议。"""
    if spec["task"] == "cls":
        return common.cross_validate_classification(
            spec["factory"], X, y_cls, folds, model_name, scale=spec["scale"]
        )
    return common.cross_validate_regression(
        spec["factory"], X, y_reg, folds, model_name, scale=spec["scale"]
    )


def feature_ablation(dataset, folds, reference: dict) -> dict:
    """4.5-1 特征消融：删除 ``ca`` / ``thal`` 后用固定参数重跑四个模型，并与全特征对照。"""
    X, y_cls, y_reg, feature_names = dataset
    X_reduced, reduced_names = drop_features(X, feature_names)
    cls_rows, reg_rows, oof_parts, payload = [], [], [], {}
    per_fold_rows = []

    for label, spec in fixed_model_specs().items():
        full = reference[label]
        reduced = _cross_validate(spec, X_reduced, y_cls, y_reg, folds, label)
        assert_oof_covers(reduced["oof"], folds, label)
        oof_parts.append(reduced["oof"].copy())
        metrics = common.CLS_METRICS if spec["task"] == "cls" else common.REG_METRICS
        row = {
            "model": label,
            "n_features_full": int(full["n_features"]),
            "n_features_reduced": int(len(reduced_names)),
        }
        for metric in metrics:
            row[f"full_{metric}"] = float(full["summary"][metric])
            row[f"reduced_{metric}"] = float(reduced["summary"][metric])
            row[f"delta_{metric}"] = row[f"reduced_{metric}"] - row[f"full_{metric}"]
            # 逐折验证指标可重算上表的折均值
            fold_mean = float(np.mean([fold[metric] for fold in reduced["per_fold"]]))
            if metric == "rmse":
                fold_mean = float(np.sqrt(np.mean([fold["mse"] for fold in reduced["per_fold"]])))
            _assert_close(f"{label}.{metric}（逐折重算折均值）", fold_mean, row[f"reduced_{metric}"])
        for fold in reduced["per_fold"]:
            fold_row = {"model": label, "task": spec["task"], "fold": int(fold["fold"])}
            for metric in metrics:
                fold_row[metric] = float(fold[metric])
            per_fold_rows.append(fold_row)
        (cls_rows if spec["task"] == "cls" else reg_rows).append(row)
        payload[label] = {
            "task": spec["task"],
            "full": full["summary"],
            "reduced": reduced["summary"],
            "delta": {metric: row[f"delta_{metric}"] for metric in metrics},
        }

    if int(np.isnan(X_reduced).sum()) != 0:
        raise ValueError("删除 ca / thal 后仍有缺失值，与数据事实不符")
    return {
        "cls_table": pd.DataFrame(cls_rows),
        "reg_table": pd.DataFrame(reg_rows),
        "oof": pd.concat(oof_parts, ignore_index=True),
        "per_fold": pd.DataFrame(per_fold_rows),
        "payload": payload,
        "features_reduced": reduced_names,
    }


def full_feature_reference(config: dict, n_features: int) -> dict:

    """从 Phase 2 候选表读取四个固定配置的全特征指标，并与 summary JSON 逐项核对。"""
    linear = pd.read_csv(PHASE2_DIR / "cls_candidates_linear.csv")
    rbf = pd.read_csv(PHASE2_DIR / "cls_candidates_rbf.csv")
    depth = pd.read_csv(PHASE2_DIR / "reg_depth_candidates.csv")
    ridge = pd.read_csv(PHASE2_DIR / "reg_ridge_candidates.csv")

    def one_row(frame: pd.DataFrame, mask, name: str) -> pd.Series:
        selected = frame.loc[mask]
        if len(selected) != 1:
            raise ValueError(f"{name} 在 Phase 2 候选表中命中 {len(selected)} 行，预期 1 行")
        return selected.iloc[0]

    # label -> (任务, 候选表来源, 命中的行, cls_summary / regress_summary 中的键)
    specs = {
        LINEAR_LABEL: ("cls", "cls_candidates_linear.csv", one_row(linear, np.isclose(linear["C"], 1.0), LINEAR_LABEL), "linear"),
        RBF_LABEL: (
            "cls",
            "cls_candidates_rbf.csv",
            one_row(
                rbf,
                np.isclose(rbf["C"], 1.0) & (rbf["gamma"].astype(str) == "0.01"),
                RBF_LABEL,
            ),
            "rbf",
        ),
        TREE_LABEL: ("reg", "reg_depth_candidates.csv", one_row(depth, depth["max_depth"] == 3, TREE_LABEL), "tree_depth"),
        RIDGE_LABEL: (
            "reg",
            "reg_ridge_candidates.csv",
            one_row(ridge, np.isclose(ridge["alpha"], EXPECTED_RIDGE_ALPHA), RIDGE_LABEL),
            "ridge",
        ),
    }

    reference = {}
    for label, (task, csv_name, row, summary_key) in specs.items():
        metrics = common.CLS_METRICS if task == "cls" else common.REG_METRICS
        summary = {metric: float(row[metric]) for metric in metrics}
        expected = _config_summary(config, task, summary_key)
        for metric in metrics:
            _assert_close(f"{label}.{metric}（Phase 2 候选表与 summary）", summary[metric], expected[metric])
        reference[label] = {
            "task": task,
            "summary": summary,
            "n_features": int(n_features),
            "source": f"results/phase2/{csv_name}（{label}）",
        }
    return reference

def _key_numbers(features: dict, standardization: dict, splits: dict, capacity: dict,
                 reg_as_cls: dict, errors: dict) -> dict:
    """汇总 STATUS / analysis 需要引用的关键数字。"""
    return {
        "feature_ablation_delta": {
            label: payload["delta"] for label, payload in features["payload"].items()
        },
        "standardization": {
            kernel: {
                "scaled_best_C": payload["scaled_best"]["C"],
                "scaled_best_auc": payload["scaled_best"]["summary"]["auc"],
                "unscaled_best_C": payload["unscaled_best"]["C"],
                "unscaled_best_auc": payload["unscaled_best"]["summary"]["auc"],
                "best_c_drifted": payload["best_c_drifted"],
                "delta_auc_best": payload["delta_auc_best"],
            }
            for kernel, payload in standardization["payload"].items()
        },
        "single_split": splits["payload"],
        "capacity": capacity["payload"],
        "regression_as_classifier": {
            "ridge_fold_mean_auc": reg_as_cls["payload"]["ridge_fold_mean_auc"],
            "ridge_pooled_oof_auc": reg_as_cls["payload"]["ridge_pooled_oof_auc"],
            "thresholds": [
                {key: item[key] for key in ("threshold", "accuracy", "f1", "positive_rate")}
                for item in reg_as_cls["payload"]["ridge_thresholds"]
            ],
            "svm": {
                label: {key: values[key] for key in ("accuracy", "f1", "auc")}
                for label, values in reg_as_cls["payload"]["svm"].items()
            },
            "delta_auc_vs_linear_svm": reg_as_cls["payload"]["delta_auc_vs_linear_svm"],
            "delta_accuracy_vs_linear_svm": reg_as_cls["payload"]["delta_accuracy"],
            "delta_f1_vs_linear_svm": reg_as_cls["payload"]["delta_f1"],
            "best_threshold_by_accuracy": reg_as_cls["payload"]["best_threshold_by_accuracy"],
        },
        "depth_error": {
            "delta_fold_mean_r2": errors["payload"]["delta_fold_mean_r2"],
            "delta_fold_mean_mae": errors["payload"]["delta_fold_mean_mae"],
            "models": errors["payload"]["models"],
        },
    }


def run(verbose: bool = True) -> dict:
    """执行 Phase 3：四项消融、回归转分类与指标逆序分析，写出 ``results/phase3/`` 产物。"""
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)

    config = load_phase2_config()
    X, y_cls, y_reg, feature_names = common.load_dataset()
    folds = common.load_splits(n=X.shape[0])
    reference = full_feature_reference(config, len(feature_names))

    features = feature_ablation((X, y_cls, y_reg, feature_names), folds, reference)
    _write_frame(PHASE3_DIR / "feat_ablation_cls.csv", features["cls_table"])
    _write_frame(PHASE3_DIR / "feat_ablation_reg.csv", features["reg_table"])
    _write_frame(PHASE3_DIR / "feat_ablation_per_fold.csv", features["per_fold"])
    _write_frame(PHASE3_DIR / "feat_ablation_oof.csv", features["oof"])

    standardization = standardization_study(X, y_cls, folds)
    _write_frame(PHASE3_DIR / "standardization_scan.csv", standardization["table"])
    _write_frame(PHASE3_DIR / "standardization_per_fold.csv", standardization["per_fold"])

    splits = single_split_study(X, y_reg, folds, reference[TREE_LABEL]["summary"])
    _write_frame(PHASE3_DIR / "split_vs_fold.csv", splits["table"])

    capacity = capacity_study(X, y_reg, folds, len(feature_names))
    _write_frame(PHASE3_DIR / "capacity_scan.csv", capacity["table"])
    _write_frame(PHASE3_DIR / "capacity_per_fold.csv", capacity["per_fold"])
    _write_frame(PHASE3_DIR / "capacity_best_poly_oof.csv", capacity["best_poly_oof"])

    reg_as_cls = regression_as_classifier_study(config, folds)
    _write_frame(PHASE3_DIR / "reg_as_classifier.csv", reg_as_cls["table"])
    _write_frame(PHASE3_DIR / "reg_as_classifier_per_fold.csv", reg_as_cls["per_fold"])
    _write_frame(PHASE3_DIR / "reg_as_classifier_oof.csv", reg_as_cls["oof"])

    ranking = depth_ranking()
    _write_frame(PHASE3_DIR / "depth_ranking.csv", ranking["table"])

    errors = depth_error_study(X, y_reg, folds)
    _write_frame(PHASE3_DIR / "depth_error_contribution.csv", errors["table"])
    _write_frame(PHASE3_DIR / "depth_error_oof.csv", errors["oof"])

    artifacts = [
        PHASE3_DIR / name
        for name in (
            "feat_ablation_cls.csv",
            "feat_ablation_reg.csv",
            "feat_ablation_per_fold.csv",
            "feat_ablation_oof.csv",
            "standardization_scan.csv",
            "standardization_per_fold.csv",
            "split_vs_fold.csv",
            "capacity_scan.csv",
            "capacity_per_fold.csv",
            "capacity_best_poly_oof.csv",
            "reg_as_classifier.csv",
            "reg_as_classifier_per_fold.csv",
            "reg_as_classifier_oof.csv",
            "depth_ranking.csv",
            "depth_error_contribution.csv",
            "depth_error_oof.csv",
            "phase3_summary.json",
        )
    ]
    summary = {
        "phase": "Phase 3",
        "seed": common.SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "reused_phase2_settings": {
            "linear": config["linear"]["params"],
            "rbf": config["rbf"]["params"],
            "tree": config["tree"]["params"],
            "ridge_alpha": config["ridge"]["alpha"],
            "chosen_classifier": config["chosen_classifier"],
            "validation": "参数与四项指标均与 Phase 2 summary / 候选表逐项核对通过",
        },
        "grids": {
            "ablate_features": list(ABLATE_FEATURES),
            "standardization_C": [float(value) for value in C_GRID],
            "rbf_gamma": RBF_GAMMA,
            "split_seeds": [int(seed) for seed in SPLIT_SEEDS],
            "split_test_size": TEST_SIZE,
            "poly_degree": POLY_DEGREE,
            "poly_alphas": [float(alpha) for alpha in POLY_ALPHAS],
            "thresholds": [float(value) for value in THRESHOLDS],
        },
        "feature_ablation": {
            "features_reduced": features["features_reduced"],
            "models": features["payload"],
        },
        "standardization": standardization["payload"],
        "single_split": splits["payload"],
        "capacity": capacity["payload"],
        "regression_as_classifier": reg_as_cls["payload"],
        "depth_ranking": ranking["payload"],
        "depth_error": errors["payload"],
        "key_numbers": _key_numbers(features, standardization, splits, capacity, reg_as_cls, errors),
        "artifacts": [str(path) for path in artifacts],
        "caveat": (
            "消融与阈值表均为同一固定五折上的对照与探索性结果；阈值事后挑选的最佳成绩不是独立验证结果"
        ),
    }
    _write_json(PHASE3_DIR / "phase3_summary.json", summary)

    if verbose:
        fmt = lambda value: f"{value:.6f}"
        print("=" * 78)
        print("Phase 3 · 4.5 四项消融 / 对照实验")
        print("=" * 78)
        print("\n[1] 特征消融（删除 ca、thal）")
        print(features["cls_table"].to_string(index=False, float_format=fmt))
        print(features["reg_table"].to_string(index=False, float_format=fmt))
        print("\n[2] 标准化对照（折均验证 AUC 最优）")
        print(standardization["table"].to_string(index=False, float_format=fmt))
        print("\n[3] 单次划分与固定五折（回归树 depth=3）")
        print(splits["table"].to_string(index=False, float_format=fmt))
        print(f"折均 R² {splits['payload']['fold_mean_r2']:.6f}；十次划分 "
              f"min {splits['payload']['r2_min']:.6f}, max {splits['payload']['r2_max']:.6f}, "
              f"mean {splits['payload']['r2_mean']:.6f}, std(ddof=0) {splits['payload']['r2_std_ddof0']:.6f}")
        print("\n[4] 模型容量对照（一次 vs 二次特征 Ridge）")
        print(capacity["table"].to_string(index=False, float_format=fmt))
        print("\n[5] 回归模型转分类器")
        print(reg_as_cls["table"].to_string(index=False, float_format=fmt))
        print("\n[6] 指标逆序与大误差贡献")
        print(ranking["table"].to_string(index=False, float_format=fmt))
        print(errors["table"].to_string(index=False, float_format=fmt))
        print(f"\n产物目录: {PHASE3_DIR}")
    return summary


if __name__ == "__main__":
    run()

