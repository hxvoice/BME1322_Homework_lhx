"""Assignment 4 · Phase 1 入口：四个固定配置的复现核对。

运行方式（两种均可；数据目录由脚本位置确定，不依赖调用者工作目录）：

    python assignment4/reproduce.py          # 仓库根目录
    cd assignment4 && python reproduce.py

本脚本只做 PLAN 的 Phase 1：用自己的管线复现四个必做模型的固定超参数结果，与课程
``baselines.py`` 的参考值逐项比较，并把产物写入 ``assignment4/results/``。
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402  (须先修正 sys.path，才能从任意工作目录导入)

RESULTS_DIR = SCRIPT_DIR / "results"
TOL = 0.01

#: (核对键, 模型名, 估计器类, 显式参数, 是否标准化)；键名须与课程脚本完全一致
CLS_CONFIGS = (
    (
        "cleveland/cls/SVM (linear)",
        "SVM (linear)",
        SVC,
        {"kernel": "linear", "C": 1},
        True,
    ),
    (
        "cleveland/cls/SVM (RBF)",
        "SVM (RBF)",
        SVC,
        {"kernel": "rbf", "C": 1, "gamma": "scale"},
        True,
    ),
)
REG_CONFIGS = (
    (
        "cleveland/reg/Regression Tree (d=3)",
        "Regression Tree (d=3)",
        DecisionTreeRegressor,
        {"max_depth": 3, "random_state": common.SEED},
        False,
    ),
    ("cleveland/reg/Ridge (alpha=1)", "Ridge (alpha=1)", Ridge, {"alpha": 1.0}, True),
)
EXPECTED_ITEMS = len(CLS_CONFIGS) * len(common.CLS_METRICS) + len(REG_CONFIGS) * len(
    common.REG_METRICS
)


def make_factory(estimator_class, params: dict):
    """返回估计器工厂：每折都构造一个全新的、未拟合的估计器。"""
    return lambda: estimator_class(**params)


def parse_trailing_json(text: str) -> dict:
    """从课程脚本输出中取出末尾的 JSON 块（其前面是中文表格文字）。"""
    decoder = json.JSONDecoder()
    stripped = text.rstrip()
    for start in range(len(stripped) - 1, -1, -1):
        if stripped[start] != "{":
            continue
        try:
            obj, end = decoder.raw_decode(stripped, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and end == len(stripped):
            return obj
    raise ValueError("未能在课程脚本输出中找到完整的 JSON 块")


def run_course_baseline(data_dir: Path):
    """在数据目录下运行原始课程脚本，返回 (参考结果, 原始 stdout)。"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, "baselines.py", "--json"],
        cwd=str(data_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "课程 baselines.py 运行失败：\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return parse_trailing_json(proc.stdout), proc.stdout


def compare_with_reference(mine: dict, reference: dict, tol: float) -> pd.DataFrame:
    """逐项比较自己的指标与课程基线，返回核对表。"""
    rows = []
    for key, metrics in mine.items():
        if key not in reference:
            raise KeyError(f"课程参考结果中缺少核对键: {key}")
        for metric, my_value in metrics.items():
            if metric not in reference[key]:
                raise KeyError(f"课程参考结果 {key} 缺少指标: {metric}")
            base_value = float(reference[key][metric])
            diff = float(my_value) - base_value
            rows.append(
                {
                    "model": key,
                    "metric": metric,
                    "baseline": base_value,
                    "mine": float(my_value),
                    "diff": diff,
                    "passed": abs(diff) <= tol,
                }
            )
    return pd.DataFrame(rows)


def bundle_payload(bundle: dict, metric_names) -> dict:
    """把逐折评估结果整理成可序列化结构（丢弃内部字段 ``mse``）。"""
    return {
        "per_fold": [
            {**common.public_metrics(fold, metric_names), "fold": int(fold["fold"])}
            for fold in bundle["per_fold"]
        ],
        "fold_mean": common.public_metrics(bundle["summary"], metric_names),
        "pooled_oof": common.public_metrics(bundle["pooled"], metric_names),
    }


def write_json(path: Path, payload) -> None:
    """写 JSON，禁用 NaN / Infinity，保证产物可直接被下游解析。"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(common.jsonable(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def print_checks(X, y_cls, y_reg, feature_names, folds) -> dict:
    """打印并返回数据检查结果。"""
    missing = {name: int(np.isnan(X[:, j]).sum()) for j, name in enumerate(feature_names)}
    distribution = {int(k): int(v) for k, v in zip(*np.unique(y_reg, return_counts=True))}
    pos_ratios = [float(y_cls[test].mean()) for _, test in folds]
    print("\n[1] 数据与划分检查")
    print(f"    X: {X.shape[0]} 行 × {X.shape[1]} 列 | 缺失单元格 {int(np.isnan(X).sum())} 个")
    print(f"    逐列缺失: {{{', '.join(f'{k}: {v}' for k, v in missing.items() if v)}}}")
    print(f"    标签分布: {distribution} | num>0 正例比例 {float(y_cls.mean()):.6f}")
    print(f"    测试集大小: {[int(te.size) for _, te in folds]}")
    print("    各折正例比例: " + ", ".join(f"{r:.4f}" for r in pos_ratios))
    print("    划分校验: PASS（整数索引、折内唯一、折间互斥、并集覆盖全部样本）")
    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": list(feature_names),
        "missing_total": int(np.isnan(X).sum()),
        "missing_per_column": missing,
        "label_distribution": distribution,
        "positive_ratio": float(y_cls.mean()),
        "test_sizes": [int(te.size) for _, te in folds],
        "test_positive_ratio": pos_ratios,
    }


def print_summary(title: str, name: str, summary: dict, metric_names) -> None:
    cells = "  ".join(f"{metric}={summary[metric]:.6f}" for metric in metric_names)
    print(f"    {title} {name:<28} {cells}")


def main() -> int:
    print("=" * 78)
    print("Assignment 4 · Phase 1 — 四个固定配置的复现核对")
    print("=" * 78)
    print(
        f"环境: Python {platform.python_version()} | numpy {np.__version__} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | seed={common.SEED}"
    )
    print(f"数据目录: {common.DATA_DIR}")

    X, y_cls, y_reg, feature_names = common.load_dataset()
    folds = common.load_splits(n=X.shape[0])
    data_info = print_checks(X, y_cls, y_reg, feature_names, folds)

    print("\n[2] 自己的结果（逐折指标等权平均）")
    cls_results, reg_results, oof_parts = {}, {}, []
    for key, name, estimator_class, params, scale in CLS_CONFIGS:
        result = common.cross_validate_classification(
            make_factory(estimator_class, params), X, y_cls, folds, name, scale=scale
        )
        cls_results[key] = result
        oof_parts.append(result["oof"])
        print_summary("分类", key, result["summary"], common.CLS_METRICS)
    for key, name, estimator_class, params, scale in REG_CONFIGS:
        result = common.cross_validate_regression(
            make_factory(estimator_class, params), X, y_reg, folds, name, scale=scale
        )
        reg_results[key] = result
        oof_parts.append(result["oof"])
        print_summary("回归", key, result["summary"], common.REG_METRICS)

    ref_cls = common.reference_classification(y_cls, folds)
    ref_reg = common.reference_regression(y_reg, folds)
    oof_parts.extend([ref_cls["oof"], ref_reg["oof"]])
    print_summary("参考线", "分类/多数类", ref_cls["summary"], common.CLS_METRICS)
    print_summary("参考线", "回归/训练均值", ref_reg["summary"], common.REG_METRICS)

    mine = {key: result["summary"] for key, result in {**cls_results, **reg_results}.items()}
    reference, _ = run_course_baseline(common.DATA_DIR)
    checks = compare_with_reference(mine, reference, TOL)

    print(f"\n[3] 与课程 baselines.py 的逐项比对（容差 {TOL}）")
    print(f"    {'模型':<36}{'指标':>10}{'基线':>12}{'我的':>12}{'差值':>14}{'结果':>8}")
    for row in checks.itertuples(index=False):
        status = "PASS" if row.passed else "FAIL"
        print(
            f"    {row.model:<36}{row.metric:>10}{row.baseline:>12.6f}"
            f"{row.mine:>12.6f}{row.diff:>+14.9f}{status:>8}"
        )
    max_abs_diff = float(checks["diff"].abs().max())
    passed = int(checks["passed"].sum())
    total = int(len(checks))
    print(f"    项目数 {total}/{EXPECTED_ITEMS} | 通过 {passed} | 最大绝对差值 {max_abs_diff:.3e}")

    if total != EXPECTED_ITEMS:
        print(f"    结论: FAIL — 核对项数量不符（期望 {EXPECTED_ITEMS}，实际 {total}）")
        return 1
    if not checks["passed"].all():
        print("    结论: FAIL — 以下项目超出容差：")
        failed = checks.loc[~checks["passed"], ["model", "metric", "diff"]]
        for row in failed.itertuples(index=False):
            print(f"      {row.model} / {row.metric}: {row.diff:+.9f}")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    detail = {
        "phase": "Phase 1",
        "seed": common.SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "data": {"path": str(common.DATA_DIR), **data_info},
        "splits": {
            "n_folds": len(folds),
            "test_sizes": data_info["test_sizes"],
            "test_positive_ratio": data_info["test_positive_ratio"],
            "coverage": "测试集互斥且并集覆盖全部样本；训练集为对应测试集的补集",
        },
        "configs": {
            "classification": [
                {
                    "key": key,
                    "model": estimator_class.__name__,
                    "params": dict(params),
                    "scale": scale,
                }
                for key, _name, estimator_class, params, scale in CLS_CONFIGS
            ],
            "regression": [
                {
                    "key": key,
                    "model": estimator_class.__name__,
                    "params": dict(params),
                    "scale": scale,
                }
                for key, _name, estimator_class, params, scale in REG_CONFIGS
            ],
        },
        "classification": {
            key: bundle_payload(result, common.CLS_METRICS)
            for key, result in cls_results.items()
        },
        "regression": {
            key: bundle_payload(result, common.REG_METRICS)
            for key, result in reg_results.items()
        },
        "references": {
            "classification_majority_class": bundle_payload(ref_cls, common.CLS_METRICS),
            "regression_train_mean": bundle_payload(ref_reg, common.REG_METRICS),
        },
        "reproduction": {
            "tolerance": TOL,
            "total_items": total,
            "passed_items": passed,
            "max_abs_diff": max_abs_diff,
        },
    }

    write_json(RESULTS_DIR / "baseline_reference.json", reference)
    write_json(RESULTS_DIR / "mine.json", mine)
    checks.to_csv(
        RESULTS_DIR / "reproduction_check.csv",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )
    write_json(RESULTS_DIR / "phase1_details.json", detail)
    pd.concat(oof_parts, ignore_index=True).to_csv(
        RESULTS_DIR / "oof_predictions.csv",
        index=False,
        float_format="%.17g",
        na_rep="",
        lineterminator="\n",
    )

    print("\n[4] 产物")
    for name in (
        "baseline_reference.json",
        "mine.json",
        "reproduction_check.csv",
        "phase1_details.json",
        "oof_predictions.csv",
    ):
        path = RESULTS_DIR / name
        print(f"    {path}  ({path.stat().st_size} bytes)")
    print("\n结论: PASS — 四个必做模型的全部指标与课程基线一致（差值 ≤ 0.01）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
