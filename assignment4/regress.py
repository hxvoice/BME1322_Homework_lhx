"""Assignment 4 · Phase 2B/2C：回归树复杂度控制与岭回归正则化。

运行（两种均可）：

    python assignment4/regress.py
    cd assignment4 && python regress.py

产物写入 ``assignment4/results/phase2/`` 与 ``assignment4/figures/``；导入本模块不运行实验。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, export_text

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402  (须先修正 sys.path)
import plotting  # noqa: E402

RESULTS_DIR = SCRIPT_DIR / "results" / "phase2"
PHASE1_DIR = SCRIPT_DIR / "results"
FIGURES_DIR = SCRIPT_DIR / "figures"

DEPTH_GRID = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None)
PRUNE_QUANTILES = tuple(round(0.1 * i, 1) for i in range(11))
ALPHA_GRID = (1e-6, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
BASELINE_DEPTH = 3
BASELINE_ALPHA = 1.0
NEAR_OLS_ALPHA = 1e-6
DEMO_FOLD = 0
TOL_TIE = 1e-12
TOL_COURSE = 0.01


def depth_label(depth) -> str:
    return "None（不限制）" if depth is None else f"max_depth={depth}"


def depth_tick(depth) -> str:
    return "None" if depth is None else str(depth)


def scan_depths(X, y, folds) -> list[dict]:
    """预剪枝扫描：``max_depth`` 从 1 到 10 再加不限制深度。"""
    candidates = []
    for order, depth in enumerate(DEPTH_GRID):
        result = common.cross_validate_regression(
            lambda d=depth: DecisionTreeRegressor(max_depth=d, random_state=common.SEED),
            X,
            y,
            folds,
            depth_label(depth),
            scale=False,
            with_train=True,
            diagnose_tree=True,
        )
        per_fold = result["per_fold"]
        candidates.append(
            {
                "order": order,
                "max_depth": depth,
                "label": depth_label(depth),
                "summary": result["summary"],
                "train_summary": {
                    metric: float(np.mean([fold["train"][metric] for fold in per_fold]))
                    for metric in common.REG_METRICS
                },
                "complexity_summary": {
                    "depth": float(np.mean([fold["complexity"]["depth"] for fold in per_fold])),
                    "leaves": float(np.mean([fold["complexity"]["leaves"] for fold in per_fold])),
                    "min_leaf_samples": int(
                        min(fold["complexity"]["min_leaf_samples"] for fold in per_fold)
                    ),
                    "median_leaf_samples": float(
                        np.mean([fold["complexity"]["median_leaf_samples"] for fold in per_fold])
                    ),
                },
                "per_fold": per_fold,
                "pooled": result["pooled"],
                "oof": result["oof"],
            }
        )
    return candidates


def select_depth(candidates: list[dict]) -> dict:
    """按逐折平均 R² 选择；1e-12 内平局时优先较浅的树（候选顺序即为深度升序）。"""
    return min(candidates, key=lambda cand: (-round(cand["summary"]["r2"], 12), cand["order"]))


def select_prefer_larger(candidates: list[dict]) -> dict:
    """按逐折平均 R² 选择；1e-12 内平局时优先 order 更大者（更强剪枝 / 更大 alpha）。"""
    return min(candidates, key=lambda cand: (-round(cand["summary"]["r2"], 12), -cand["order"]))


def imputed_train(train_X):
    """只用本折训练数据拟合中位数填补器，返回填补后的训练矩阵与填补器。"""
    imputer = SimpleImputer(strategy="median").fit(train_X)
    return imputer.transform(train_X), imputer


def pruning_alphas(train_X, train_y) -> np.ndarray:
    """在本折训练数据（先按训练折中位数填补）上生成升序去重的 ccp_alpha 候选。

    路径只使用本折训练数据，不在全表上生成依赖标签的剪枝路径，避免影响固定测试折的评估。
    """
    filled, _ = imputed_train(train_X)
    tree = DecisionTreeRegressor(random_state=common.SEED)
    path = tree.cost_complexity_pruning_path(filled, train_y)
    return np.unique(path.ccp_alphas)


def quantile_indices(n_candidates: int) -> list[int]:
    """固定分位规则：``floor(q * (m - 1))``，m 为该折路径候选个数。"""
    if n_candidates < 1:
        raise ValueError("剪枝路径候选不能为空")
    return [int(np.floor(q * (n_candidates - 1))) for q in PRUNE_QUANTILES]


def scan_pruning(X, y, folds) -> list[dict]:
    """后剪枝：每折用本折路径的实际 alpha（按固定分位规则选取）重训并评估。

    各折的数值 alpha 可能不同；比较的是同一条分位规则，而不是同一个数值 alpha。
    """
    records = [
        {"order": order, "q": q, "per_fold": [], "oof_parts": []}
        for order, q in enumerate(PRUNE_QUANTILES)
    ]
    for fold_no, (tr, te) in enumerate(folds):
        alphas = pruning_alphas(X[tr], y[tr])
        for record, index in zip(records, quantile_indices(len(alphas))):
            alpha = float(alphas[index])
            pipe = common.build_pipeline(
                DecisionTreeRegressor(
                    max_depth=None, random_state=common.SEED, ccp_alpha=alpha
                ),
                scale=False,
            )
            pipe.fit(X[tr], y[tr])
            y_pred = pipe.predict(X[te])
            test_metrics = common.regression_metrics(y[te], y_pred)
            record["per_fold"].append(
                {
                    "fold": fold_no,
                    "alpha": alpha,
                    "alpha_index": int(index),
                    "n_path_candidates": int(len(alphas)),
                    **{metric: test_metrics[metric] for metric in common.REG_METRICS},
                    "mse": test_metrics["mse"],
                    "train_r2": common.regression_metrics(y[tr], pipe.predict(X[tr]))["r2"],
                    "complexity": common.tree_complexity(pipe.named_steps["model"]),
                }
            )
            record["oof_parts"].append((fold_no, te, y_pred))

    candidates = []
    for record in records:
        per_fold = record["per_fold"]
        oof = pd.concat(
            [
                pd.DataFrame({"fold": fold_no, "row": np.asarray(te, dtype=int),
                              "y_true": y[te], "y_pred": pred})
                for fold_no, te, pred in record["oof_parts"]
            ],
            ignore_index=True,
        ).sort_values("row", kind="mergesort").reset_index(drop=True)
        candidates.append(
            {
                "order": record["order"],
                "q": record["q"],
                "label": f"ccp_alpha 分位 q={record['q']:.1f}",
                "summary": {
                    "r2": float(np.mean([fold["r2"] for fold in per_fold])),
                    "mae": float(np.mean([fold["mae"] for fold in per_fold])),
                    "rmse": float(np.sqrt(np.mean([fold["mse"] for fold in per_fold]))),
                },
                "train_summary": {
                    "r2": float(np.mean([fold["train_r2"] for fold in per_fold])),
                },
                "complexity_summary": {
                    "depth": float(np.mean([fold["complexity"]["depth"] for fold in per_fold])),
                    "leaves": float(np.mean([fold["complexity"]["leaves"] for fold in per_fold])),
                    "min_leaf_samples": int(
                        min(fold["complexity"]["min_leaf_samples"] for fold in per_fold)
                    ),
                    "median_leaf_samples": float(
                        np.mean([fold["complexity"]["median_leaf_samples"] for fold in per_fold])
                    ),
                },
                "alpha_summary": {
                    "min": float(min(fold["alpha"] for fold in per_fold)),
                    "median": float(np.median([fold["alpha"] for fold in per_fold])),
                    "max": float(max(fold["alpha"] for fold in per_fold)),
                },
                "per_fold": per_fold,
                "oof": oof,
            }
        )
    return candidates


def scan_ridge(X, y, folds, feature_names) -> list[dict]:
    """在跨数个数量级的 alpha 网格上做五折扫描，并保存每折 13 个标准化系数。"""
    candidates = []
    for order, alpha in enumerate(ALPHA_GRID):
        result = common.cross_validate_regression(
            lambda a=alpha: Ridge(alpha=a),
            X,
            y,
            folds,
            f"Ridge alpha={alpha:g}",
            scale=True,
            with_train=True,
        )
        coef_rows = []
        for fold_no, (tr, _te) in enumerate(folds):
            pipe = common.build_pipeline(Ridge(alpha=alpha), scale=True)
            pipe.fit(X[tr], y[tr])
            model = pipe.named_steps["model"]
            coef_rows.append(
                {
                    "fold": fold_no,
                    "intercept": float(np.ravel(model.intercept_)[0]),
                    "coefficients": [float(v) for v in np.ravel(model.coef_)],
                }
            )
        coef_matrix = np.asarray([row["coefficients"] for row in coef_rows], dtype=float)
        candidates.append(
            {
                "order": order,
                "alpha": float(alpha),
                "label": f"Ridge alpha={alpha:g}",
                "summary": result["summary"],
                "train_summary": {
                    metric: float(
                        np.mean([fold["train"][metric] for fold in result["per_fold"]])
                    )
                    for metric in common.REG_METRICS
                },
                "coef_by_fold": coef_rows,
                "coef_mean": coef_matrix.mean(axis=0).tolist(),
                "coef_std": coef_matrix.std(axis=0).tolist(),
                "feature_names": list(feature_names),
                "per_fold": result["per_fold"],
                "pooled": result["pooled"],
                "oof": result["oof"],
            }
        )
    return candidates


def correlation_summary(X, folds, feature_names) -> pd.DataFrame:
    """各训练折填补后特征相关矩阵的平均（仅作描述，不用于全表预处理或筛选特征）。"""
    matrices = []
    for tr, _te in folds:
        filled, _ = imputed_train(X[tr])
        matrices.append(np.corrcoef(filled, rowvar=False))
    mean_corr = np.mean(matrices, axis=0)
    return pd.DataFrame(mean_corr, index=feature_names, columns=feature_names)


def depth_frame(candidates: list[dict]) -> pd.DataFrame:
    """预剪枝汇总表：验证指标、训练 R²、树复杂度。"""
    rows = []
    for cand in candidates:
        row = {
            "label": cand["label"],
            "max_depth": "" if cand["max_depth"] is None else cand["max_depth"],
        }
        for metric in common.REG_METRICS:
            row[metric] = cand["summary"][metric]
        row["train_r2"] = cand["train_summary"]["r2"]
        row["r2_gap"] = row["train_r2"] - row["r2"]
        row.update(cand["complexity_summary"])
        rows.append(row)
    return pd.DataFrame(rows)


def depth_per_fold_frame(candidates: list[dict]) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        for fold in cand["per_fold"]:
            row = {"label": cand["label"], "fold": int(fold["fold"])}
            for metric in common.REG_METRICS:
                row[metric] = fold[metric]
            row["train_r2"] = fold["train"]["r2"]
            row.update(fold["complexity"])
            rows.append(row)
    return pd.DataFrame(rows)


def prune_frame(candidates: list[dict]) -> pd.DataFrame:
    """后剪枝汇总表：分位规则、各折实际 alpha 范围、叶数/深度与指标。"""
    rows = []
    for cand in candidates:
        row = {"label": cand["label"], "q": cand["q"]}
        for metric in common.REG_METRICS:
            row[metric] = cand["summary"][metric]
        row["train_r2"] = cand["train_summary"]["r2"]
        row["alpha_min"] = cand["alpha_summary"]["min"]
        row["alpha_median"] = cand["alpha_summary"]["median"]
        row["alpha_max"] = cand["alpha_summary"]["max"]
        row.update(cand["complexity_summary"])
        rows.append(row)
    return pd.DataFrame(rows)


def prune_per_fold_frame(candidates: list[dict]) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        for fold in cand["per_fold"]:
            row = {
                "label": cand["label"],
                "q": cand["q"],
                "fold": int(fold["fold"]),
                "alpha": fold["alpha"],
                "alpha_index": fold["alpha_index"],
                "n_path_candidates": fold["n_path_candidates"],
                "train_r2": fold["train_r2"],
            }
            for metric in common.REG_METRICS:
                row[metric] = fold[metric]
            row.update(fold["complexity"])
            rows.append(row)
    return pd.DataFrame(rows)


def ridge_frame(candidates: list[dict]) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        row = {"label": cand["label"], "alpha": cand["alpha"]}
        for metric in common.REG_METRICS:
            row[metric] = cand["summary"][metric]
        row["train_r2"] = cand["train_summary"]["r2"]
        row["r2_gap"] = row["train_r2"] - row["r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def ridge_per_fold_frame(candidates: list[dict]) -> pd.DataFrame:
    """保存每个 alpha 的逐折训练与验证指标，供汇总结果追溯。"""
    rows = []
    for cand in candidates:
        for fold in cand["per_fold"]:
            row = {"label": cand["label"], "alpha": cand["alpha"], "fold": int(fold["fold"])}
            for metric in (*common.REG_METRICS, "mse"):
                row[metric] = fold[metric]
                row[f"train_{metric}"] = fold["train"][metric]
            rows.append(row)
    return pd.DataFrame(rows)


def ridge_coef_frame(candidates: list[dict]) -> pd.DataFrame:
    """alpha × 折 × 特征的长表，并附折均值与折间标准差。"""
    rows = []
    for cand in candidates:
        for fold in cand["coef_by_fold"]:
            for feature, value in zip(cand["feature_names"], fold["coefficients"]):
                rows.append(
                    {
                        "alpha": cand["alpha"],
                        "fold": int(fold["fold"]),
                        "intercept": fold["intercept"],
                        "feature": feature,
                        "coefficient": value,
                        "coefficient_std": np.nan,
                    }
                )
        mean_intercept = float(np.mean([row["intercept"] for row in cand["coef_by_fold"]]))
        for feature, mean_value, std_value in zip(
            cand["feature_names"], cand["coef_mean"], cand["coef_std"]
        ):
            rows.append(
                {
                    "alpha": cand["alpha"],
                    "fold": "mean",
                    "intercept": mean_intercept,
                    "feature": feature,
                    "coefficient": mean_value,
                    "coefficient_std": std_value,
                }
            )
    return pd.DataFrame(rows)


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(common.jsonable(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def baseline_check(entries) -> pd.DataFrame:
    """重跑基线配置，并与 Phase 1 结果、课程基线逐项比较。"""
    phase1 = _load_json(PHASE1_DIR / "mine.json")
    course = _load_json(PHASE1_DIR / "baseline_reference.json")
    rows = []
    for key, summary in entries:
        for metric in common.REG_METRICS:
            value = float(summary[metric])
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


def summary_row(role: str, name: str, summary: dict, extra: dict | None = None) -> dict:
    row = {"role": role, "model": name}
    for metric in common.REG_METRICS:
        row[metric] = float(summary[metric])
    if extra:
        row.update(extra)
    return row


def run(verbose: bool = True) -> dict:
    """执行 Phase 2B/2C：树深扫描、代价复杂度剪枝、岭回归与系数分析。"""
    import platform

    import matplotlib
    import sklearn

    plotting.setup()
    X, _y_cls, y, feature_names = common.load_dataset()
    folds = common.load_splits(n=X.shape[0])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    depths = scan_depths(X, y, folds)
    best_depth = select_depth(depths)
    full_tree = next(cand for cand in depths if cand["max_depth"] is None)
    base_tree = next(cand for cand in depths if cand["max_depth"] == BASELINE_DEPTH)

    prunes = scan_pruning(X, y, folds)
    best_prune = select_prefer_larger(prunes)

    ridges = scan_ridge(X, y, folds, feature_names)
    best_ridge = select_prefer_larger(ridges)
    base_ridge = next(cand for cand in ridges if np.isclose(cand["alpha"], BASELINE_ALPHA))
    near_ols = next(cand for cand in ridges if np.isclose(cand["alpha"], NEAR_OLS_ALPHA))

    corr = correlation_summary(X, folds, feature_names)
    depth_ticks = [depth_tick(depth) for depth in DEPTH_GRID]

    depth_df = depth_frame(depths)
    prune_df = prune_frame(prunes)
    ridge_df = ridge_frame(ridges)

    figures = [
        plotting.two_panel_lines(
            [
                (depth_ticks, depth_df["train_r2"], "训练 R²"),
                (depth_ticks, depth_df["r2"], "验证 R²"),
            ],
            [
                (depth_ticks, depth_df["mae"], "验证 MAE"),
                (depth_ticks, depth_df["rmse"], "验证 RMSE"),
            ],
            FIGURES_DIR / "reg_depth_curve.png",
            left_title="R²：训练 vs 验证",
            right_title="误差：MAE / RMSE",
            left_ylabel="R²",
            right_ylabel="误差（num 等级）",
            xlabel="max_depth（None = 不限制）",
            suptitle="回归树预剪枝：深度与验证性能（五折平均）",
        ),
        plotting.two_panel_lines(
            [(depth_ticks, depth_df["leaves"], "叶节点数")],
            [
                (depth_ticks, depth_df["min_leaf_samples"], "叶内最小样本数"),
                (depth_ticks, depth_df["median_leaf_samples"], "叶内样本数中位数"),
            ],
            FIGURES_DIR / "reg_depth_complexity.png",
            left_title="叶节点数",
            right_title="叶内训练样本数",
            left_ylabel="叶节点数",
            right_ylabel="样本数",
            xlabel="max_depth（None = 不限制）",
            suptitle="回归树复杂度：深度、叶数与叶内样本量（五折平均）",
        ),
        plotting.two_panel_lines(
            [
                (prune_df["q"], prune_df["train_r2"], "训练 R²"),
                (prune_df["q"], prune_df["r2"], "验证 R²"),
            ],
            [
                (prune_df["q"], prune_df["mae"], "验证 MAE"),
                (prune_df["q"], prune_df["rmse"], "验证 RMSE"),
            ],
            FIGURES_DIR / "reg_prune_curve.png",
            left_title="R²：训练 vs 验证",
            right_title="误差：MAE / RMSE",
            left_ylabel="R²",
            right_ylabel="误差（num 等级）",
            xlabel="ccp_alpha 分位规则 q（0 = 完整树，1 = 最强剪枝）",
            suptitle="回归树后剪枝：分位规则与验证性能（五折平均）",
        ),
        plotting.two_panel_lines(
            [
                (ridge_df["alpha"], ridge_df["train_r2"], "训练 R²"),
                (ridge_df["alpha"], ridge_df["r2"], "验证 R²"),
            ],
            [
                (ridge_df["alpha"], ridge_df["mae"], "验证 MAE"),
                (ridge_df["alpha"], ridge_df["rmse"], "验证 RMSE"),
            ],
            FIGURES_DIR / "reg_ridge_alpha_curve.png",
            left_title="R²：训练 vs 验证",
            right_title="误差：MAE / RMSE",
            left_ylabel="R²",
            right_ylabel="误差（num 等级）",
            xlabel="alpha（对数刻度）",
            xscale="log",
            suptitle="岭回归：正则化强度与验证性能（五折平均）",
        ),
        plotting.coef_path(
            ridge_coef_frame(ridges).query("fold == 'mean'"),
            FIGURES_DIR / "reg_ridge_coef_path.png",
            title="岭回归系数路径（标准化特征，五折平均）",
        ),
        plotting.corr_heatmap(
            corr,
            FIGURES_DIR / "reg_corr_heatmap.png",
            title="特征相关矩阵（各训练折填补后相关矩阵的平均）",
        ),
    ]

    demo_alpha = float(best_prune["per_fold"][DEMO_FOLD]["alpha"])
    demo_train, _demo_test = folds[DEMO_FOLD]
    demo_pipe = common.build_pipeline(
        DecisionTreeRegressor(
            max_depth=None, random_state=common.SEED, ccp_alpha=demo_alpha
        ),
        scale=False,
    )
    demo_pipe.fit(X[demo_train], y[demo_train])
    demo_tree = demo_pipe.named_steps["model"]
    figures.append(
        plotting.tree_structure(
            demo_tree,
            feature_names,
            FIGURES_DIR / "reg_pruned_tree_fold0.png",
            title=(
                f"折 {DEMO_FOLD} 训练子集：{best_prune['label']} 的剪枝树"
                f"（实际 alpha={demo_alpha:.6g}；仅显示前两层）"
            ),
            max_depth=2,
        )
    )
    with open(
        RESULTS_DIR / "reg_pruned_tree_fold0.txt", "w", encoding="utf-8", newline="\n"
    ) as f:
        f.write(
            f"# 折 {DEMO_FOLD} 训练子集；规则 {best_prune['label']}；实际 ccp_alpha={demo_alpha:.17g}\n"
        )
        f.write(
            f"# 完整剪枝树：深度 {demo_tree.get_depth()}，叶节点 {demo_tree.get_n_leaves()}；"
            f"参数 {demo_tree.get_params()}\n"
        )
        f.write(export_text(demo_tree, feature_names=list(feature_names), decimals=3))

    reference = _load_json(PHASE1_DIR / "phase1_details.json")["references"][
        "regression_train_mean"
    ]["fold_mean"]
    summary_table = pd.DataFrame(
        [
            summary_row("基线（固定超参）", f"回归树 max_depth={BASELINE_DEPTH}", base_tree["summary"]),
            summary_row("扫描最优（预剪枝）", best_depth["label"], best_depth["summary"]),
            summary_row("基线（固定超参）", f"Ridge alpha={BASELINE_ALPHA:g}", base_ridge["summary"]),
            summary_row("扫描最优", best_ridge["label"], best_ridge["summary"]),
            summary_row("参考线", "全预测训练均值（折内）", reference),
        ]
    )
    pruning_table = pd.DataFrame(
        [
            summary_row("完整树", "max_depth=None", full_tree["summary"], full_tree["complexity_summary"]),
            summary_row("最优预剪枝", best_depth["label"], best_depth["summary"], best_depth["complexity_summary"]),
            summary_row("最优后剪枝", best_prune["label"], best_prune["summary"], best_prune["complexity_summary"]),
            summary_row(
                "固定深度（基线）",
                f"max_depth={BASELINE_DEPTH}",
                base_tree["summary"],
                base_tree["complexity_summary"],
            ),
        ]
    )
    checks = baseline_check(
        [
            (f"cleveland/reg/Regression Tree (d={BASELINE_DEPTH})", base_tree["summary"]),
            (f"cleveland/reg/Ridge (alpha={BASELINE_ALPHA:g})", base_ridge["summary"]),
        ]
    )
    coef_compare = pd.DataFrame(
        {
            "feature": list(feature_names),
            "coef_near_ols": near_ols["coef_mean"],
            "coef_selected": best_ridge["coef_mean"],
            "coef_selected_std": best_ridge["coef_std"],
        }
    )
    coef_compare["delta"] = coef_compare["coef_selected"] - coef_compare["coef_near_ols"]
    coef_compare["abs_ratio_vs_near_ols"] = (
        coef_compare["coef_selected"].abs() / coef_compare["coef_near_ols"].abs()
    )
    near_ols_norm = float(np.linalg.norm(near_ols["coef_mean"]))
    selected_norm = float(np.linalg.norm(best_ridge["coef_mean"]))

    artifacts = {
        "reg_depth_candidates.csv": depth_df,
        "reg_depth_per_fold.csv": depth_per_fold_frame(depths),
        "reg_prune_candidates.csv": prune_df,
        "reg_prune_per_fold.csv": prune_per_fold_frame(prunes),
        "reg_ridge_candidates.csv": ridge_df,
        "reg_ridge_per_fold.csv": ridge_per_fold_frame(ridges),
        "reg_ridge_coefs.csv": ridge_coef_frame(ridges),
        "reg_ridge_coef_compare.csv": coef_compare,
        "reg_summary_table.csv": summary_table,
        "reg_pruning_table.csv": pruning_table,
        "reg_baseline_check.csv": checks,
    }
    for name, frame in artifacts.items():
        frame.to_csv(
            RESULTS_DIR / name, index=False, float_format="%.17g", lineterminator="\n"
        )
    corr.to_csv(RESULTS_DIR / "reg_corr_mean.csv", float_format="%.17g", lineterminator="\n")

    def oof_for(cand: dict) -> pd.DataFrame:
        frame = cand["oof"].copy()
        frame["model"] = cand["label"]
        if "y_score" not in frame.columns:
            frame["y_score"] = np.nan
        return frame[["model", "fold", "row", "y_true", "y_pred", "y_score"]]

    oof_best = pd.concat(
        [oof_for(best_depth), oof_for(best_prune), oof_for(best_ridge)], ignore_index=True
    )
    oof_best.to_csv(
        RESULTS_DIR / "reg_oof_best.csv", index=False, float_format="%.17g", lineterminator="\n"
    )

    corr_pairs = []
    names = list(corr.columns)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            corr_pairs.append(
                {"feature_a": names[i], "feature_b": names[j], "corr": float(corr.iloc[i, j])}
            )
    corr_pairs.sort(key=lambda pair: -abs(pair["corr"]))

    summary = {
        "phase": "Phase 2B/2C",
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
            "max_depth": [None if depth is None else int(depth) for depth in DEPTH_GRID],
            "prune_quantiles": list(PRUNE_QUANTILES),
            "ridge_alpha": list(ALPHA_GRID),
        },
        "selection_rules": {
            "depth": "逐折平均 R² 最大；1e-12 内视为平局，取较浅的树",
            "pruning": "逐折平均 R² 最大；1e-12 内视为平局，取更强剪枝（较大 q）",
            "ridge": "逐折平均 R² 最大；1e-12 内视为平局，取较大 alpha",
            "note": "预剪枝与后剪枝都以 max_depth=None 的完整树为参照；后剪枝起点亦为完整树",
        },
        "tree_depth": {
            "best": {
                "label": best_depth["label"],
                "params": {"max_depth": best_depth["max_depth"], "random_state": common.SEED},
                "summary": best_depth["summary"],
                "train_summary": best_depth["train_summary"],
                "complexity": best_depth["complexity_summary"],
            },
            "full_tree": {
                "label": full_tree["label"],
                "summary": full_tree["summary"],
                "train_summary": full_tree["train_summary"],
                "complexity": full_tree["complexity_summary"],
            },
            "baseline_depth3": {
                "label": base_tree["label"],
                "summary": base_tree["summary"],
                "complexity": base_tree["complexity_summary"],
            },
            "candidates": depth_df.to_dict("records"),
        },
        "pruning": {
            "rule": (
                "每折在本折训练数据（先按训练折中位数填补）上调用 cost_complexity_pruning_path，"
                "对升序去重的 alpha 取索引 floor(q*(m-1))，再按该 alpha 重训本折；"
                "各折数值 alpha 不同，比较的是同一条分位规则"
            ),
            "best": {
                "label": best_prune["label"],
                "q": best_prune["q"],
                "summary": best_prune["summary"],
                "train_summary": best_prune["train_summary"],
                "complexity": best_prune["complexity_summary"],
                "alpha_summary": best_prune["alpha_summary"],
                "per_fold_alpha": [float(fold["alpha"]) for fold in best_prune["per_fold"]],
                "per_fold_leaves": [
                    int(fold["complexity"]["leaves"]) for fold in best_prune["per_fold"]
                ],
                "per_fold_depth": [
                    int(fold["complexity"]["depth"]) for fold in best_prune["per_fold"]
                ],
            },
            "candidates": prune_df.to_dict("records"),
            "demo_tree": {
                "fold": DEMO_FOLD,
                "alpha": demo_alpha,
                "depth": demo_tree.get_depth(),
                "leaves": demo_tree.get_n_leaves(),
                "note": "仅用第 0 折训练子集拟合，未依据任何测试成绩挑选展示折",
            },
        },
    }
    summary["ridge"] = {
        "best": {
            "label": best_ridge["label"],
            "alpha": best_ridge["alpha"],
            "summary": best_ridge["summary"],
            "train_summary": best_ridge["train_summary"],
            "feature_names": best_ridge["feature_names"],
            "coef_mean": best_ridge["coef_mean"],
            "coef_std": best_ridge["coef_std"],
        },
        "baseline_alpha1": {"label": base_ridge["label"], "summary": base_ridge["summary"]},
        "near_ols": {
            "label": near_ols["label"],
            "alpha": near_ols["alpha"],
            "summary": near_ols["summary"],
            "coef_mean": near_ols["coef_mean"],
        },
        "coef_norm": {
            "near_ols": near_ols_norm,
            "selected": selected_norm,
            "ratio_selected_over_near_ols": selected_norm / near_ols_norm,
        },
        "candidates": ridge_df.to_dict("records"),
    }
    summary["correlation"] = {
        "mean_matrix_file": str(RESULTS_DIR / "reg_corr_mean.csv"),
        "top_pairs": corr_pairs[:10],
        "note": "相关矩阵仅用于描述特征结构，未用于全表预处理或特征筛选",
    }
    summary["reference_train_mean"] = reference
    summary["baseline_check"] = {
        "items": int(len(checks)),
        "all_within_tie_1e-12": bool(checks["within_tie"].all()),
        "all_within_course_tolerance_0.01": bool(checks["within_course_tol"].all()),
        "max_abs_diff_vs_course": float(checks["diff_course"].abs().max()),
    }
    summary["figures"] = [str(path) for path in figures]
    summary["artifacts"] = [str(RESULTS_DIR / name) for name in artifacts] + [
        str(RESULTS_DIR / "reg_corr_mean.csv"),
        str(RESULTS_DIR / "reg_oof_best.csv"),
        str(RESULTS_DIR / "reg_pruned_tree_fold0.txt"),
        str(RESULTS_DIR / "regress_summary.json"),
    ]
    summary["caveat"] = (
        "扫描最优值来自同一固定五折，属调参交叉验证结果，可能偏乐观，不是独立测试集成绩"
    )
    _write_json(RESULTS_DIR / "regress_summary.json", summary)

    if verbose:
        print("=" * 78)
        print("Phase 2B/2C · 回归树复杂度控制与岭回归正则化")
        print("=" * 78)
        print(
            f"候选数：max_depth {len(depths)}、剪枝分位 {len(prunes)}、"
            f"岭回归 alpha {len(ridges)}（每个候选 5 折）"
        )
        print(summary_table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print("\n剪枝对比（完整树 / 最优预剪枝 / 最优后剪枝 / 固定深度 3）：")
        print(
            pruning_table[["role", "model", "r2", "mae", "rmse", "leaves", "depth"]].to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )
        print(f"\n最优预剪枝: {best_depth['label']}")
        print(
            f"最优后剪枝: {best_prune['label']}，各折 alpha="
            f"{[round(float(fold['alpha']), 6) for fold in best_prune['per_fold']]}"
        )
        print(
            f"最优岭回归: {best_ridge['label']}；系数范数比（所选/近似无正则）= "
            f"{selected_norm / near_ols_norm:.4f}"
        )
        print(
            "基线重跑与 Phase 1 一致: "
            f"{summary['baseline_check']['all_within_tie_1e-12']}；与课程基线 ≤ 0.01: "
            f"{summary['baseline_check']['all_within_course_tolerance_0.01']}"
        )
    return summary


if __name__ == "__main__":
    run()
