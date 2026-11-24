"""Assignment 4 · 一键复现（Phase 1–3 的全部表格与图）。

依赖版本（本机实际验证，与 requirements.txt 一致）：

    Python 3.13.9 / numpy 2.3.5 / pandas 2.3.3 / scikit-learn 1.7.2 / matplotlib 3.10.6

数据要求：课程提供的 ``heart_cleveland.csv``、``splits.json`` 与参考脚本 ``baselines.py`` 必须放在
本文件所在目录（``assignment4/``）。缺失时脚本会列出具体路径并停止，不下载数据、不向仓库写入数据。

运行方式（两种均可；路径由脚本所在目录确定，与当前工作目录无关）：

    python assignment4/main.py
    cd assignment4 && python main.py

依次重建报告引用的全部结果：

1. Phase 1：``reproduce.main()`` —— 四个固定配置复现，并调用课程 ``baselines.py --json`` 逐项核对；
2. Phase 2：``classify.run()`` 与 ``regress.run()`` —— SVM 双核扫描、回归树复杂度控制、岭回归系数；
3. Phase 3：``ablations.run()`` —— 特征消融、标准化对照、单次划分、模型容量、回归转分类、指标逆序。

不复制训练循环，全部复用现有入口；不依赖 ``results/`` 中已有的 JSON/OOF/表格（顺序执行即可生成）。
单次运行约 1–2 分钟；同机重复运行时数值产物与图文件逐字节一致（已多次用 SHA256 验证）。
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ablations  # noqa: E402
import classify  # noqa: E402
import common  # noqa: E402
import regress  # noqa: E402
import reproduce  # noqa: E402

#: 课程材料；baselines.py 是 reproduce.py 的参考实现，必须与数据同目录
REQUIRED_INPUTS = ("heart_cleveland.csv", "splits.json", "baselines.py")
PHASE1_FILES = (
    "baseline_reference.json",
    "mine.json",
    "reproduction_check.csv",
    "phase1_details.json",
    "oof_predictions.csv",
)


def missing_inputs() -> list[str]:
    """返回缺失的课程文件路径（绝对路径），供 run() 给出明确提示。"""
    return [str(SCRIPT_DIR / name) for name in REQUIRED_INPUTS if not (SCRIPT_DIR / name).is_file()]


def missing_outputs(paths) -> list[str]:
    """返回未生成的产物路径。"""
    return [str(path) for path in paths if not Path(path).is_file()]


def run(verbose: bool = True) -> dict:
    """执行四个阶段并检查产物完整性；返回运行摘要。"""
    started = time.perf_counter()
    absent = missing_inputs()
    if absent:
        if verbose:
            print("#" * 78)
            print("# Assignment 4 · 一键复现")
            print("#" * 78)
            print("缺少运行所需的课程文件：")
            for path in absent:
                print(f"  {path}")
            print(f"请把课程提供的 {'、'.join(REQUIRED_INPUTS)} 放到 {SCRIPT_DIR} 后重试。")
            print("本脚本不会下载数据，也不会把课程数据写入仓库。")
        return {
            "ok": False,
            "stage": "输入检查",
            "missing_inputs": absent,
            "missing": [],
            "timings": {},
            "counts": {"artifacts": 0, "figures": 0},
            "total_seconds": 0.0,
        }

    if verbose:
        print("#" * 78)
        print("# Assignment 4 · 一键复现（Phase 1–3）")
        print("#" * 78)
        print(
            f"环境: Python {platform.python_version()} | numpy {np.__version__} | "
            f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | seed={common.SEED}"
        )
        print(f"数据与产物目录: {SCRIPT_DIR}")

    timings: dict[str, float] = {}

    def timed(label: str, func):
        begin = time.perf_counter()
        result = func()
        timings[label] = time.perf_counter() - begin
        if verbose:
            print(f"\n[耗时] {label}: {timings[label]:.1f} s")
        return result

    code = timed("Phase 1 复现核对", reproduce.main)
    if code != 0:
        if verbose:
            print("\nPhase 1 返回非 0，停止后续阶段（请先查看上面的 FAIL 明细）。")
        return {
            "ok": False,
            "stage": "Phase 1 复现核对",
            "missing_inputs": [],
            "missing": [],
            "timings": timings,
            "counts": {"artifacts": 0, "figures": 0},
            "total_seconds": time.perf_counter() - started,
        }

    cls_summary = timed("Phase 2 分类主实验", lambda: classify.run(verbose=verbose))
    reg_summary = timed("Phase 2 回归主实验", lambda: regress.run(verbose=verbose))
    abl_summary = timed("Phase 3 四项消融", lambda: ablations.run(verbose=verbose))

    artifacts = [SCRIPT_DIR / "results" / name for name in PHASE1_FILES]
    figures: list[Path] = []
    for summary in (cls_summary, reg_summary, abl_summary):
        artifacts += [Path(path) for path in summary.get("artifacts", [])]
        figures += [Path(path) for path in summary.get("figures", [])]

    missing = missing_outputs(artifacts + figures)
    payload = {
        "ok": not missing,
        "stage": "产物检查",
        "missing_inputs": [],
        "missing": missing,
        "timings": {label: float(seconds) for label, seconds in timings.items()},
        "counts": {"artifacts": len(artifacts), "figures": len(figures)},
        "total_seconds": float(time.perf_counter() - started),
        "report": str(SCRIPT_DIR / "report.md"),
        "analysis": str(SCRIPT_DIR / "analysis.md"),
    }

    if verbose:
        print("\n" + "=" * 78)
        print("运行摘要")
        print("=" * 78)
        for label, seconds in payload["timings"].items():
            print(f"  {label:<22}{seconds:>8.1f} s")
        print(f"  {'合计':<22}{payload['total_seconds']:>8.1f} s")
        print(f"  数据文件 {payload['counts']['artifacts']} 个、图 {payload['counts']['figures']} 张")
        if missing:
            print("  缺少产物：")
            for path in missing:
                print(f"    {path}")
        else:
            print("  产物完整性：PASS（报告引用的文件全部存在）")
        print(f"\n报告: {payload['report']}")
        print(f"讨论题: {payload['analysis']}")
    return payload


def main() -> int:
    """命令行入口；成功返回 0，失败返回 1。"""
    payload = run()
    if payload["ok"]:
        print(
            f"\n结论: PASS — {payload['counts']['artifacts']} 个数据文件与 "
            f"{payload['counts']['figures']} 张图已重建，报告中的表格与图均可追溯。"
        )
        return 0
    if payload["missing_inputs"]:
        print("\n结论: FAIL — 缺少课程数据/参考脚本，详见上方路径。")
    else:
        print(f"\n结论: FAIL — 阶段「{payload['stage']}」未通过。")
        for path in payload["missing"]:
            print(f"  缺少产物: {path}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
