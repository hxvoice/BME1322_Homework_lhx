"""Assignment 4 · Phase 2A：SVM 双核主实验（C / gamma 扫描）。

运行（两种均可，数据目录由脚本位置确定）：

    python assignment4/classify.py
    cd assignment4 && python classify.py

产物写入 ``assignment4/results/phase2/``（CSV/JSON）与 ``assignment4/figures/``（PNG）。
本模块只暴露函数，导入时不运行实验；Phase 4 的 main.py 可直接调用 :func:`run`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402  (须先修正 sys.path)
import plotting  # noqa: E402

RESULTS_DIR = SCRIPT_DIR / "results" / "phase2"
PHASE1_DIR = SCRIPT_DIR / "results"
FIGURES_DIR = SCRIPT_DIR / "figures"

C_GRID = (0.1, 1.0, 10.0, 100.0)
GAMMA_GRID = ("scale", 0.01, 0.1, 1.0, 10.0)
BASELINE_C = 1.0
BASELINE_GAMMA = "scale"
TOL_TIE = 1e-12
TOL_COURSE = 0.01
LABELS = ("num=0（无显著狭窄）", "num>0（显著狭窄）")


def gamma_label(gamma) -> str:
    """gamma 的展示名：'scale' 原样保留，数值保留足够位数。"""
    return "scale" if isinstance(gamma, str) else f"{gamma:g}"


def candidate_label(kernel: str, c_value: float, gamma=None) -> str:
    if kernel == "linear":
        return f"SVM linear C={c_value:g}"
    return f"SVM rbf C={c_value:g} gamma={gamma_label(gamma)}"


def scan_kernel(X, y, folds, kernel: str, c_values, gamma_values=None) -> list[dict]:
    """对给定核的 (C, gamma) 网格做固定五折扫描，返回按候选顺序排列的结果列表。

    每个候选保存逐折验证指标、逐折训练指标（``train``）、汇总值与折外预测。
    """
    gammas = (None,) if gamma_values is None else tuple(gamma_values)
    candidates: list[dict] = []
    order = 0
    for c_value in c_values:
        for gamma in gammas:
            params = {"kernel": kernel, "C": float(c_value)}
            if gamma is not None:
                params["gamma"] = gamma
            result = common.cross_validate_classification(
                lambda p=params: SVC(**p),
                X,
                y,
                folds,
                candidate_label(kernel, c_value, gamma),
                scale=True,
                with_train=True,
            )
            candidates.append(
                {
                    "order": order,
                    "kernel": kernel,
                    "C": float(c_value),
                    "gamma": gamma,
                    "label": candidate_label(kernel, c_value, gamma),
                    "params": params,
                    "summary": result["summary"],
                    "train_summary": {
                        "accuracy": float(np.mean([f["train"]["accuracy"] for f in result["per_fold"]])),
                        "auc": float(np.mean([f["train"]["auc"] for f in result["per_fold"]])),
                    },
                    "per_fold": result["per_fold"],
                    "pooled": result["pooled"],
                    "oof": result["oof"],
                }
            )
            order += 1
    return candidates


def select_best(candidates: list[dict]) -> dict:
    """按逐折平均 AUC 最大选参，1e-12 内视为平局。

    平局时依次比较：较小 C → 候选顺序。候选顺序本身按 ``gamma='scale'`` 优先、随后数值
    gamma 升序排列，因此这条规则固定、可在执行前复述，不依赖结果临时调整。
    """
    return min(
        candidates,
        key=lambda cand: (-round(cand["summary"]["auc"], 12), cand["C"], cand["order"]),
    )


def _gamma_key(gamma):
    """用于在候选中匹配 gamma 的可比较键。"""
    if gamma is None:
        return None
    if isinstance(gamma, str):
        return ("str", gamma)
    return ("num", f"{float(gamma):.12g}")


def find_candidate(candidates: list[dict], c_value: float, gamma=None) -> dict:
    """按 (C, gamma) 找到对应候选；找不到时报错而不静默返回。"""
    target = (_gamma_key(gamma), float(c_value))
    for cand in candidates:
        if np.isclose(cand["C"], float(c_value)) and _gamma_key(cand["gamma"]) == target[0]:
            return cand
    raise KeyError(f"候选中找不到 C={c_value}, gamma={gamma}")


def candidates_frame(candidates: list[dict]) -> pd.DataFrame:
    """候选汇总表：验证五项指标、训练指标与过拟合差距。"""
    rows = []
    for cand in candidates:
        row = {
            "label": cand["label"],
            "kernel": cand["kernel"],
            "C": cand["C"],
            "gamma": "" if cand["gamma"] is None else gamma_label(cand["gamma"]),
        }
        for metric in common.CLS_METRICS:
            row[metric] = cand["summary"][metric]
        row["train_accuracy"] = cand["train_summary"]["accuracy"]
        row["train_auc"] = cand["train_summary"]["auc"]
        row["auc_gap"] = row["train_auc"] - row["auc"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_fold_frame(candidates: list[dict]) -> pd.DataFrame:
    """逐候选逐折明细（含训练指标）。"""
    rows = []
    for cand in candidates:
        for fold in cand["per_fold"]:
            row = {"label": cand["label"], "fold": int(fold["fold"])}
            for metric in common.CLS_METRICS:
                row[metric] = fold[metric]
            row["train_accuracy"] = fold["train"]["accuracy"]
            row["train_auc"] = fold["train"]["auc"]
            rows.append(row)
    return pd.DataFrame(rows)


def per_class_payload(oof: pd.DataFrame) -> dict:
    """逐类指标：逐折均值 + 拼接 OOF 整体值，并给出两类 AUC。

    二分类下正类 AUC 用 (标签, 分数)，负类 AUC 用 (反转标签, 反转分数)，两者数值相同；
    报告中不把同一个 AUC 写成两个不同的成绩。
    """
    y_true = oof["y_true"].to_numpy()
    y_pred = oof["y_pred"].to_numpy()
    y_score = oof["y_score"].to_numpy()
    pooled = common.per_class_metrics(y_true, y_pred)
    pooled["auc_positive"] = float(roc_auc_score(y_true, y_score))
    pooled["auc_negative"] = float(roc_auc_score(1 - y_true, -y_score))

    per_fold = []
    for fold_no, group in oof.groupby("fold", sort=True):
        metrics = common.per_class_metrics(
            group["y_true"].to_numpy(), group["y_pred"].to_numpy()
        )
        metrics["fold"] = int(fold_no)
        per_fold.append(metrics)

    def mean_of(*path):
        values = []
        for fold in per_fold:
            node = fold
            for key in path:
                node = node[key]
            values.append(float(node))
        return float(np.mean(values))

    fold_mean = {
        "negative": {k: mean_of("negative", k) for k in ("precision", "recall", "f1", "support")},
        "positive": {k: mean_of("positive", k) for k in ("precision", "recall", "f1", "support")},
        "sensitivity": mean_of("sensitivity"),
        "specificity": mean_of("specificity"),
        "auc_note": "二分类下两类 AUC 数值相同：正类用 (标签, 分数)，负类用 (反转标签, 反转分数)",
    }
    return {"fold_mean": fold_mean, "pooled_oof": pooled, "per_fold": per_fold}


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def baseline_check(baselines: list[dict]) -> pd.DataFrame:
    """重跑基线配置，并与 Phase 1 结果、课程基线逐项比较。"""
    phase1 = _load_json(PHASE1_DIR / "mine.json")
    course = _load_json(PHASE1_DIR / "baseline_reference.json")
    rows = []
    for cand in baselines:
        key = (
            "cleveland/cls/SVM (linear)"
            if cand["kernel"] == "linear"
            else "cleveland/cls/SVM (RBF)"
        )
        for metric in common.CLS_METRICS:
            value = float(cand["summary"][metric])
            phase1_value = float(phase1[key][metric])
            course_value = float(course[key][metric])
            rows.append(
                {
                    "key": key,
                    "metric": metric,
                    "phase1": phase1_value,
                    "phase2": value,
                    "diff_phase1": value - phase1_value,
                    "course_baseline": course_value,
                    "diff_course": value - course_value,
                    "within_tie": abs(value - phase1_value) <= TOL_TIE,
                    "within_course_tol": abs(value - course_value) <= TOL_COURSE,
                }
            )
    return pd.DataFrame(rows)


def summary_row(role: str, cand: dict) -> dict:
    row = {
        "role": role,
        "model": cand["label"],
        "params": json.dumps(cand["params"], ensure_ascii=False, sort_keys=True),
    }
    for metric in common.CLS_METRICS:
        row[metric] = float(cand["summary"][metric])
    return row


def summary_table(rows: list[dict], reference: dict) -> pd.DataFrame:
    """分类总表：两核的固定基线与扫描最优，末尾附多数类参考线。"""
    reference_row = {
        "role": "参考线",
        "model": "全预测多数类（折内）",
        "params": "训练折多数类",
    }
    for metric in common.CLS_METRICS:
        reference_row[metric] = float(reference[metric])
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([reference_row])], ignore_index=True)


def per_class_frame(models: dict) -> pd.DataFrame:
    """把逐类指标整理成一张表：逐折均值与拼接 OOF 两种口径。"""
    rows = []
    for name, payload in models.items():
        for label, key in (("num>0", "positive"), ("num=0", "negative")):
            fold_row = {"model": name, "scope": "fold_mean", "class": label}
            fold_row.update(payload["fold_mean"][key])
            fold_row["sensitivity"] = payload["fold_mean"]["sensitivity"]
            fold_row["specificity"] = payload["fold_mean"]["specificity"]
            rows.append(fold_row)

            pooled_row = {"model": name, "scope": "pooled_oof", "class": label}
            pooled_row.update(payload["pooled_oof"][key])
            pooled_row["sensitivity"] = payload["pooled_oof"]["sensitivity"]
            pooled_row["specificity"] = payload["pooled_oof"]["specificity"]
            pooled_row["auc_positive"] = payload["pooled_oof"]["auc_positive"]
            pooled_row["auc_negative"] = payload["pooled_oof"]["auc_negative"]
            rows.append(pooled_row)
    return pd.DataFrame(rows)


def _write_json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(common.jsonable(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run(verbose: bool = True) -> dict:
    """执行 Phase 2A：线性核 C 扫描、RBF 全网格、图表与产物，返回摘要字典。"""
    import platform

    import sklearn

    plotting.setup()
    X, y, _, feature_names = common.load_dataset()
    folds = common.load_splits(n=X.shape[0])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    linear = scan_kernel(X, y, folds, "linear", C_GRID)
    rbf = scan_kernel(X, y, folds, "rbf", C_GRID, GAMMA_GRID)
    best_linear = select_best(linear)
    best_rbf = select_best(rbf)
    base_linear = find_candidate(linear, BASELINE_C)
    base_rbf = find_candidate(rbf, BASELINE_C, BASELINE_GAMMA)

    if round(best_rbf["summary"]["auc"], 12) > round(best_linear["summary"]["auc"], 12):
        chosen, chosen_reason = best_rbf, "RBF 核最优配置的平均 AUC 更高"
    else:
        chosen, chosen_reason = best_linear, "线性核平均 AUC 不低于 RBF（更高；若平局则按预先约定选更简单的线性核）"

    per_class = {
        "SVM (linear) 最优": per_class_payload(best_linear["oof"]),
        "SVM (RBF) 最优": per_class_payload(best_rbf["oof"]),
    }
    chosen_cm = common.confusion_matrix_counts(
        chosen["oof"]["y_true"].to_numpy(), chosen["oof"]["y_pred"].to_numpy()
    )
    chosen_per_class = common.per_class_metrics(
        chosen["oof"]["y_true"].to_numpy(), chosen["oof"]["y_pred"].to_numpy()
    )

    gamma_cols = [gamma_label(g) for g in GAMMA_GRID]
    rbf_df = candidates_frame(rbf)
    c_order = sorted(rbf_df["C"].unique())
    linear_df = candidates_frame(linear)

    def pivot(column: str) -> pd.DataFrame:
        return (
            rbf_df.pivot(index="C", columns="gamma", values=column)
            .reindex(index=c_order, columns=gamma_cols)
        )

    train_pivot = pivot("train_auc")
    val_pivot = pivot("auc")
    gap_pivot = pivot("auc_gap")
    auc_low = float(min(train_pivot.to_numpy().min(), val_pivot.to_numpy().min()))
    auc_high = float(max(train_pivot.to_numpy().max(), val_pivot.to_numpy().max()))
    gap_abs = float(np.abs(gap_pivot.to_numpy()).max())

    figures = [
        plotting.heatmap(
            val_pivot,
            FIGURES_DIR / "cls_rbf_val_auc_heatmap.png",
            title="RBF 核 C × gamma 网格：五折平均验证 AUC",
            xlabel="gamma",
            ylabel="C",
            cbar_label="验证 AUC",
        ),
        plotting.heatmap_panels(
            [
                (train_pivot, "训练折 AUC", auc_low, auc_high),
                (val_pivot, "验证折 AUC", auc_low, auc_high),
                (gap_pivot, "差距（训练 − 验证）", -gap_abs, gap_abs),
            ],
            FIGURES_DIR / "cls_rbf_train_val_auc.png",
            xlabel="gamma",
            ylabel="C",
            cbar_label="AUC",
            suptitle="RBF 核：训练 AUC vs 验证 AUC（五折平均；前两图共用色标）",
        ),
        plotting.line_figure(
            [
                (linear_df["C"], linear_df["train_auc"], "训练折 AUC"),
                (linear_df["C"], linear_df["auc"], "验证折 AUC"),
            ],
            FIGURES_DIR / "cls_linear_c_curve.png",
            xlabel="C（对数刻度）",
            ylabel="AUC",
            title="线性核：C 扫描（五折平均）",
            xscale="log",
        ),
        plotting.confusion(
            chosen_cm,
            list(LABELS),
            FIGURES_DIR / "cls_confusion_matrix.png",
            title="最优分类模型：折外预测混淆矩阵（303 例）",
            model_label=chosen["label"],
        ),
    ]

    reference = _load_json(PHASE1_DIR / "phase1_details.json")["references"][
        "classification_majority_class"
    ]["fold_mean"]
    table = summary_table(
        [
            summary_row("基线（固定超参）", base_linear),
            summary_row("扫描最优", best_linear),
            summary_row("基线（固定超参）", base_rbf),
            summary_row("扫描最优", best_rbf),
        ],
        reference,
    )
    checks = baseline_check([base_linear, base_rbf])

    artifacts = {
        "cls_candidates_linear.csv": candidates_frame(linear),
        "cls_candidates_rbf.csv": rbf_df,
        "cls_candidates_per_fold.csv": per_fold_frame(linear + rbf),
        "cls_baseline_check.csv": checks,
        "cls_summary_table.csv": table,
        "cls_best_per_class.csv": per_class_frame(per_class),
    }
    for name, frame in artifacts.items():
        frame.to_csv(
            RESULTS_DIR / name, index=False, float_format="%.17g", lineterminator="\n"
        )
    pd.DataFrame(
        chosen_cm,
        index=["true_num=0", "true_num>0"],
        columns=["pred_num=0", "pred_num>0"],
    ).to_csv(RESULTS_DIR / "cls_confusion_matrix.csv", lineterminator="\n")
    oof_best = pd.concat([best_linear["oof"], best_rbf["oof"]], ignore_index=True)
    oof_best["chosen"] = oof_best["model"] == chosen["label"]
    oof_best.to_csv(
        RESULTS_DIR / "cls_oof_best.csv", index=False, float_format="%.17g", lineterminator="\n"
    )

    import matplotlib

    summary = {
        "phase": "Phase 2A",
        "seed": common.SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "grids": {
            "C": [float(c) for c in C_GRID],
            "gamma": [gamma_label(g) for g in GAMMA_GRID],
            "linear_candidates": len(linear),
            "rbf_candidates": len(rbf),
        },
        "selection_rule": (
            "按逐折平均验证 AUC 最大选择；差值在 1e-12 内视为平局，"
            "依次比较较小 C、候选顺序（gamma='scale' 优先，随后数值 gamma 升序）"
        ),
        "baseline": {"linear": base_linear["summary"], "rbf": base_rbf["summary"]},
        "best": {
            "linear": {
                "label": best_linear["label"],
                "params": best_linear["params"],
                "summary": best_linear["summary"],
                "train_summary": best_linear["train_summary"],
                "delta_vs_baseline": {
                    metric: best_linear["summary"][metric] - base_linear["summary"][metric]
                    for metric in common.CLS_METRICS
                },
            },
            "rbf": {
                "label": best_rbf["label"],
                "params": best_rbf["params"],
                "summary": best_rbf["summary"],
                "train_summary": best_rbf["train_summary"],
                "delta_vs_baseline": {
                    metric: best_rbf["summary"][metric] - base_rbf["summary"][metric]
                    for metric in common.CLS_METRICS
                },
            },
        },
        "chosen": {
            "label": chosen["label"],
            "params": chosen["params"],
            "reason": chosen_reason,
            "summary": chosen["summary"],
            "pooled_oof": chosen["pooled"],
            "confusion_matrix": chosen_cm,
            "sensitivity": chosen_per_class["sensitivity"],
            "specificity": chosen_per_class["specificity"],
            "per_class_pooled": chosen_per_class,
        },
        "per_class_best": per_class,
        "reference_majority": reference,
        "baseline_check": {
            "items": int(len(checks)),
            "all_within_tie_1e-12": bool(checks["within_tie"].all()),
            "all_within_course_tolerance_0.01": bool(checks["within_course_tol"].all()),
            "max_abs_diff_vs_course": float(checks["diff_course"].abs().max()),
        },
        "oof_coverage": {
            "rows_per_model": int(oof_best.groupby("model").size().min()),
            "chosen_rows": int((oof_best["chosen"]).sum()),
        },
        "figures": [str(path) for path in figures],
        "artifacts": [str(RESULTS_DIR / name) for name in artifacts]
        + [
            str(RESULTS_DIR / "cls_confusion_matrix.csv"),
            str(RESULTS_DIR / "cls_oof_best.csv"),
            str(RESULTS_DIR / "cls_summary.json"),
        ],
        "caveat": "扫描最优值来自同一固定五折，属调参交叉验证结果，可能偏乐观，不是独立测试集成绩",
    }
    _write_json(RESULTS_DIR / "cls_summary.json", summary)

    if verbose:
        print("=" * 78)
        print("Phase 2A · SVM 双核主实验")
        print("=" * 78)
        print(f"候选数：linear {len(linear)}、RBF {len(rbf)}（每个候选 5 折）")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print(f"\n线性核最优: {best_linear['label']}")
        print(f"RBF 核最优: {best_rbf['label']}")
        print(f"最终选择: {chosen['label']}（{chosen_reason}）")
        print(
            "基线重跑与 Phase 1 一致: "
            f"{summary['baseline_check']['all_within_tie_1e-12']}；"
            "与课程基线 ≤ 0.01: "
            f"{summary['baseline_check']['all_within_course_tolerance_0.01']}"
        )
    return summary


if __name__ == "__main__":
    run()
