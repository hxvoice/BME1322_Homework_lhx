"""A4 参考基线：Cleveland 心脏病数据，分类 + 回归两条任务线。

用法：
    python3 baselines.py                  # 心脏病（303 例）
    python3 baselines.py --json           # 机器可读输出，便于与自己的结果逐项比对
    python3 baselines.py --verify mine.json

--verify 用法（对应作业 2.5 的「复现核对」）：
    用自己的管线按相同固定超参跑一遍，把指标存成如下 JSON，再交给 --verify 比对：

        {
          "cleveland/cls/SVM (RBF)":  {"accuracy": 0.838, "auc": 0.8975},
          "cleveland/reg/Linear Regression": {"r2": 0.523, "mae": 0.635},
          "cleveland/cls/Decision Tree (d=3)": {"accuracy": 0.779, "auc": 0.809}
        }

    键的格式为 "cleveland/<cls|reg>/<模型名>"，模型名与下表的 name 一致。
    只填你想核对的项即可，未填的项会被跳过。

依赖：numpy scikit-learn pandas。运行时间 < 10 秒。输出为确定性的：
同样的输入跑两次，数字逐位相同。所以对不上是你自己的流程问题，不是随机性。
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    make_scorer,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
MAE = make_scorer(mean_absolute_error, greater_is_better=False)


def load_splits(key):
    """读取课程固定的 5 折划分，返回 [(train_idx, test_idx), ...]。"""
    with open("splits.json", encoding="utf-8") as f:
        folds = json.load(f)[key]["folds"]
    n = sum(len(f) for f in folds)
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, test), np.asarray(test)) for test in folds]

CLASSIFIERS = [
    ("KNN (k=5)", KNeighborsClassifier(5), True),
    ("Naive Bayes", GaussianNB(), False),
    ("Logistic Regression", LogisticRegression(max_iter=3000), True),
    ("SVM (linear)", SVC(kernel="linear"), True),
    ("SVM (RBF)", SVC(), True),
    ("Decision Tree (d=3)", DecisionTreeClassifier(max_depth=3, random_state=SEED), False),
]

REGRESSORS = [
    ("Linear Regression", LinearRegression(), False),
    ("Ridge (alpha=1)", Ridge(alpha=1.0), True),
    ("Lasso (alpha=0.01)", Lasso(alpha=0.01), True),
    ("SVR (RBF, C=1)", SVR(C=1.0), True),
    ("Regression Tree (d=3)", DecisionTreeRegressor(max_depth=3, random_state=SEED), False),
]


def pipeline(model, scale, impute=True):
    """统一的预处理链：中位数填补 -> 标准化（可选）-> 模型。"""
    steps = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def run_classification(X, y, label, kind, out=None):
    print(f"\n[TASK 1] 分类 · {label}")
    cv = load_splits(kind)
    print(f"         n={len(y)}  正例比例={y.mean():.3f}  {len(cv)} 折（splits.json）")
    print(f"  {'模型':<24}{'accuracy':>10}{'precision':>11}{'recall':>9}{'F1':>8}{'AUC':>8}")
    for name, model, scale in CLASSIFIERS:
        pipe = pipeline(model, scale)
        m = {
            "accuracy": cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean(),
            "precision": cross_val_score(pipe, X, y, cv=cv, scoring="precision").mean(),
            "recall": cross_val_score(pipe, X, y, cv=cv, scoring="recall").mean(),
            "f1": cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean(),
            "auc": cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean(),
        }
        if out is not None:
            out[f"{kind}/cls/{name}"] = {k: round(float(v), 6) for k, v in m.items()}
        print(f"  {name:<24}{m['accuracy']:>10.3f}{m['precision']:>11.3f}"
              f"{m['recall']:>9.3f}{m['f1']:>8.3f}{m['auc']:>8.3f}")
    # 参考：只用多数类预测
    base = max(y.mean(), 1 - y.mean())
    print(f"  {'[参考] 全预测多数类':<24}{base:>10.3f}")


def run_regression(X, y, label, kind, out=None):
    print(f"\n[TASK 2] 回归 · {label}")
    cv = load_splits(kind)
    print(f"         n={len(y)}  目标范围={y.min():.1f}–{y.max():.1f}  {len(cv)} 折（splits.json）")
    print(f"  {'模型':<24}{'R2':>8}{'MAE':>9}{'RMSE':>9}")
    for name, model, scale in REGRESSORS:
        pipe = pipeline(model, scale)
        r2 = cross_val_score(pipe, X, y, cv=cv, scoring="r2").mean()
        mae = -cross_val_score(pipe, X, y, cv=cv, scoring=MAE).mean()
        mse = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_mean_squared_error").mean()
        if out is not None:
            out[f"{kind}/reg/{name}"] = {
                "r2": round(float(r2), 6), "mae": round(float(mae), 6),
                "rmse": round(float(np.sqrt(mse)), 6)}
        print(f"  {name:<24}{r2:>8.3f}{mae:>9.3f}{np.sqrt(mse):>9.3f}")
    print(f"  {'[参考] 全预测训练集均值':<24}{0.0:>8.3f}{np.abs(y - y.mean()).mean():>9.3f}"
          f"{y.std(ddof=0):>9.3f}")


def heart(out=None):
    df = pd.read_csv("heart_cleveland.csv")
    feats = [c for c in df.columns if c != "num"]
    X = df[feats].to_numpy(dtype=float)  # 空单元格 -> NaN，交给 SimpleImputer
    num = df["num"].to_numpy(dtype=float)
    print("=" * 78)
    print("A. UCI Heart Disease (Cleveland)  n=%d  特征=%d  缺失单元格=%d"
          % (len(df), len(feats), int(np.isnan(X).sum())))
    print("   严重程度分布:", {int(k): int(v) for k, v in zip(*np.unique(num, return_counts=True))})
    print("=" * 78)
    run_classification(X, (num > 0).astype(int), "num>0（有无显著狭窄）", "cleveland", out)
    run_regression(X, num, "num 0–4（狭窄严重程度分级）", "cleveland", out)




TOL = 0.01  # 复现核对容差（作业 2.5）


def verify(mine, out):
    """把自己的指标与基线逐项比对，差值超过 TOL 的标出来。"""
    print("\n" + "=" * 78)
    print(f"复现核对（容差 {TOL}）")
    print("=" * 78)
    print(f"  {'项目':<44}{'指标':>8}{'基线':>9}{'你的':>9}{'差值':>9}  ")
    n_bad = n_missing = 0
    for key, ref in out.items():
        got = mine.get(key)
        if got is None:
            n_missing += 1
            continue
        for metric, ref_v in ref.items():
            my_v = got.get(metric)
            if my_v is None:
                continue
            d = float(my_v) - float(ref_v)
            flag = "" if abs(d) <= TOL else "  <-- 超出容差"
            if flag:
                n_bad += 1
            short = key.replace("cleveland/", "CLE/").replace("ctg/", "CTG/")
            print(f"  {short:<44}{metric:>8}{ref_v:>9.3f}{float(my_v):>9.3f}{d:>+9.3f}{flag}")
    print("-" * 78)
    if n_bad == 0:
        print("  全部在容差内。说明你的预处理、折划分与指标口径与基线一致。")
    else:
        print(f"  有 {n_bad} 项超出容差。常见原因：预处理放在了折外、用错了折、"
              f"\n  用 predict() 的硬标签算 AUC、标准化范围不对、指标未按折平均。")
    if n_missing:
        print(f"  另有 {n_missing} 个基线项你没提供，已跳过。")


if __name__ == "__main__":
    to_json = "--json" in sys.argv
    to_verify = "--verify" in sys.argv

    out = {}
    heart(out)

    if to_json:
        print()
        print(json.dumps(out, indent=2, ensure_ascii=False))
    if to_verify:
        idx = sys.argv.index("--verify")
        with open(sys.argv[idx + 1], encoding="utf-8") as f:
            verify(json.load(f), out)
