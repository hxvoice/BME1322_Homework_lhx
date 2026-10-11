# -*- coding: utf-8 -*-
"""通用五子棋实验：命令行单组 / JSON 多组；双方独立计分、逐局保存。

python tests/run_experiments.py --config tests/experiment_80_games.json
python tests/run_experiments.py --config tests/experiment_80_games.json --resume
python tests/run_experiments.py --init-config tests/my_config.json
"""

import argparse
import copy
import importlib.util
import json
import math
import multiprocessing
import random
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

import arena
from gomoku_game import GomokuGame

AI_FILES = {"random": "random_ai.py", "v1": "version/gomoku_ai_v1.py",
            "v2": "version/gomoku_ai_v2.py", "v3": "version/gomoku_ai_v3.py"}
DEFAULTS = {"name": "my_experiment", "ai_a": "v2", "ai_b": "random",
            "board": 15, "win": 5, "games": 2, "time": 0.2,
            "seed": 132200, "swap": True, "first": "black"}
EXAMPLE_CONFIG = {
    "output": "results/experiment_results.json",
    "experiments": [
        {**DEFAULTS, "name": "V2_vs_random_9x9", "board": 9, "win": 4, "games": 20},
        {**DEFAULTS, "name": "V1_vs_random_9x9", "ai_a": "v1", "board": 9,
         "win": 4, "games": 20},
        {**DEFAULTS, "name": "V2_vs_V1_15x15", "ai_b": "v1", "games": 10},
        {**DEFAULTS, "name": "V2_self_15x15", "ai_b": "v2", "games": 4},
    ],
}
FIELDS = set(DEFAULTS) | {"time_a", "time_b"}


def save_json(path, value):
    """先写临时文件再替换，避免中断留下半截 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    # Windows 读取器/杀毒程序可能短暂持有文件，重试不会改变 AI 思考计时。
    for attempt in range(40):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.05)


def _resolve(path, base):
    path = Path(path)
    return (path if path.is_absolute() else base / path).resolve()


def normalize_experiment(raw, base=SCRIPT_DIR):
    if not isinstance(raw, dict):
        raise ValueError("experiments 中每一项必须是 JSON 对象")
    unknown = set(raw) - FIELDS
    if unknown:
        raise ValueError(f"未知对局参数：{', '.join(sorted(unknown))}")
    result = {**DEFAULTS, **raw}
    for field in ("board", "win", "games", "seed"):
        if isinstance(result[field], bool) or not isinstance(result[field], int):
            raise ValueError(f"{field} 必须是整数")
    if not 5 <= result["board"] <= 15:
        raise ValueError("board 必须在 5..15 之间")
    if not 3 <= result["win"] <= result["board"]:
        raise ValueError("win 必须在 3..board 之间")
    if result["games"] < 1:
        raise ValueError("games 必须 >= 1")
    for field in ("time", "time_a", "time_b"):
        value = result.get(field, result["time"])
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{field} 必须是正的有限秒数")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{field} 数值过大") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{field} 必须是正的有限秒数")
        result[field] = value
    if not isinstance(result["swap"], bool):
        raise ValueError("swap 必须是 true 或 false")
    if result["first"] not in ("black", "white"):
        raise ValueError("first 必须是 black 或 white（A 第一局的棋色）")
    for field in ("name", "ai_a", "ai_b"):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ValueError(f"{field} 必须是非空字符串")
        if field != "name" and result[field] not in AI_FILES:
            result[field] = str(_resolve(result[field], base))
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="读取多组实验 JSON 配置")
    parser.add_argument("--init-config", type=Path, help="生成示例参数文件后退出；文件名自由指定")
    parser.add_argument("--save-config", type=Path, help="保存本次实际参数，之后可用 --config 重跑")
    parser.add_argument("--output", type=Path, help="结果 JSON 路径，默认 experiment_results.json")
    parser.add_argument("--resume", action="store_true", help="从同一结果文件继续未完成对局；参数必须一致")
    parser.add_argument("--name", help="实验名称")
    parser.add_argument("--ai-a", help="A 方：random / v1 / v2 / v3 / AI 文件路径")
    parser.add_argument("--ai-b", help="B 方：random / v1 / v2 / v3 / AI 文件路径")
    parser.add_argument("--board", type=int, help="棋盘边长 N（5..15，默认 15）")
    parser.add_argument("--win", type=int, help="连珠数 K（3..N，默认 5）")
    parser.add_argument("--games", type=int, help="对局数，默认 2；偶数可均分先后手")
    parser.add_argument("--time", type=float, help="双方每步时限（秒，默认 0.2）")
    parser.add_argument("--time-a", type=float, help="单独设置 A 方每步时限，覆盖 --time")
    parser.add_argument("--time-b", type=float, help="单独设置 B 方每步时限，覆盖 --time")
    parser.add_argument("--seed", type=int, help="基础随机种子，默认 132200；第 i 局使用 seed+i-1")
    parser.add_argument("--first", choices=("black", "white"), help="A 第一局棋色，默认 black")
    sides = parser.add_mutually_exclusive_group()
    sides.add_argument("--swap", dest="swap", action="store_true", default=None,
                       help="每局交换棋色（默认开启）")
    sides.add_argument("--no-swap", dest="swap", action="store_false", default=None,
                       help="固定双方棋色")
    parser.add_argument("--benchmark", action="store_true",
                        help="额外比较每组双方在固定非空局面的一次决策")
    return parser


def load_settings(args):
    base = Path.cwd()
    if args.config:
        config_path = args.config.resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict) or set(raw) - {"output", "experiments", "benchmark"}:
            raise ValueError("配置顶层仅允许 output、experiments、benchmark")
        base = config_path.parent
    else:
        raw = {"experiments": [{}]}
    cases = raw.get("experiments")
    if not isinstance(cases, list) or not cases:
        raise ValueError("experiments 必须是至少包含一组实验的列表")
    overrides = {field: getattr(args, field) for field in FIELDS
                 if getattr(args, field, None) is not None}
    for field in ("ai_a", "ai_b"):
        if field in overrides and overrides[field] not in AI_FILES:
            overrides[field] = str(_resolve(overrides[field], Path.cwd()))
    experiments = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("每组实验必须是 JSON 对象")
        effective = {**case, **overrides}
        if args.time is not None:
            for field in ("time_a", "time_b"):
                if getattr(args, field) is None:
                    effective.pop(field, None)
        experiments.append(normalize_experiment(effective, base))
    output_value = raw.get("output", str(SCRIPT_DIR / "results" / "experiment_results.json"))
    if not isinstance(output_value, str) or not output_value.strip():
        raise ValueError("output 必须是非空文件路径")
    output = args.output.resolve() if args.output else _resolve(output_value, base)
    benchmark = raw.get("benchmark", False)
    if not isinstance(benchmark, bool):
        raise ValueError("benchmark 必须是 true 或 false")
    return {"output": str(output), "benchmark": benchmark or args.benchmark,
            "experiments": experiments}


def load_player(specification):
    path = (PROJECT_DIR / AI_FILES[specification] if specification in AI_FILES
            else Path(specification))
    if not path.is_file():
        raise ValueError(f"AI 文件不存在：{path}")
    try:
        spec = importlib.util.spec_from_file_location(f"_experiment_ai_{time.time_ns()}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls = getattr(module, "GomokuAI", None)
        if not callable(cls) or not callable(getattr(cls, "get_move", None)):
            raise ValueError("缺少 GomokuAI 类或 get_move 方法")
    except Exception as exc:
        raise ValueError(f"AI 加载失败：{path}（{exc}）") from exc
    return {"class": cls, "file": str(path.resolve()),
            "name": str(getattr(module, "NAME", path.stem))}


def call_move(instance, board, last, limit):
    """按完成时间判超时，严格要求 (int,int) 元组；不等待超时线程。"""
    holder = {}
    def target():
        try:
            holder["move"] = instance.get_move([row[:] for row in board], last, limit)
        except BaseException as exc:
            holder["error"] = repr(exc)
        finally:
            holder["finished"] = time.perf_counter()
    start = time.perf_counter()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(max(0., start + limit - time.perf_counter()))
    observed = time.perf_counter()
    finished = holder.get("finished")
    if thread.is_alive() or finished is None or finished > start + limit:
        return None, observed - start, "timeout", "超过每步时限"
    elapsed = finished - start
    if "error" in holder:
        return None, elapsed, "exception", holder["error"]
    move = holder.get("move")
    reason = ("返回值必须是 (int, int) 元组" if not isinstance(move, tuple)
              else arena.validate_move(move, board))
    if reason is not None:
        return None, elapsed, "illegal_move", reason
    return move, elapsed, None, None


def empty_totals(config, players):
    return {"name": config["name"], "parameters": dict(config), "completed_games": 0,
            "draws": 0, "void_games": 0, "protocol_failures": 0, "average_plies": 0.,
            "players": {side: {"ai": config[f"ai_{side.lower()}"],
                               "display_name": player["name"], "file": player["file"],
                               "wins": 0, "losses": 0, "wins_as_black": 0,
                               "wins_as_white": 0, "games_as_black": 0,
                               "games_as_white": 0, "calls": 0, "total_seconds": 0.,
                               "average_step_seconds": 0., "max_step_seconds": 0.,
                               "failures": 0, "win_rate": 0.}
                        for side, player in players.items()}, "games": []}


def play_game(config, players, index, progress=None):
    random.seed(config["seed"] + index)
    a_color = 1 if config["first"] == "black" else 2
    if config["swap"] and index % 2:
        a_color = 3 - a_color
    colors = {"A": a_color, "B": 3 - a_color}
    by_color = {color: side for side, color in colors.items()}
    record = {"game": index + 1, "seed": config["seed"] + index,
              "colors": colors, "winner": None, "winner_color": None,
              "reason": None, "plies": 0, "failures": [], "moves": [],
              "timing": {s: {"calls": 0, "total_seconds": 0., "max_seconds": 0.}
                         for s in ("A", "B")}}
    instances = {}
    for side, player in players.items():
        try:
            instances[side] = player["class"](colors[side], config["board"], config["win"])
        except Exception as exc:
            record["failures"].append({"side": side, "type": "constructor", "message": repr(exc)})
    if record["failures"]:
        if len(record["failures"]) == 1:
            record["winner"] = "B" if record["failures"][0]["side"] == "A" else "A"
            record["winner_color"] = colors[record["winner"]]
        record["reason"] = "constructor_failure"
        return record
    game = GomokuGame(config["board"], config["win"])
    lasts = {1: None, 2: None}
    while not game.finished:
        color = game.current_player
        side = by_color[color]
        move, elapsed, error, message = call_move(instances[side], game.board,
                                                  lasts[3 - color], config[f"time_{side.lower()}"])
        timing = record["timing"][side]
        timing["calls"] += 1
        timing["total_seconds"] += elapsed
        timing["max_seconds"] = max(timing["max_seconds"], elapsed)
        if error:
            winner = "B" if side == "A" else "A"
            record.update(winner=winner, winner_color=colors[winner], reason=error)
            record["failures"].append({"side": side, "type": error, "message": message})
            break
        game.play_move(*move)
        lasts[color] = move
        record["moves"].append({"side": side, "color": color, "move": list(move),
                                "seconds": elapsed})
        stats = getattr(instances[side], "stats", None)
        if isinstance(stats, dict):
            record["moves"][-1]["ai_stats"] = copy.deepcopy(stats)
        if progress is not None:
            progress({"plies": game.move_count, "side": side, "seconds": elapsed})
    record["plies"] = game.move_count
    if not record["failures"]:
        if game.winner == 0:
            record.update(reason="draw", winner_color=0)
        else:
            record.update(winner=by_color[game.winner], winner_color=game.winner, reason="K-in-a-row")
    return record


def _game_worker(connection, config, index):
    """每局独立进程，退出时回收全部 AI 线程，超时不影响下一局。"""
    try:
        players = {side: load_player(config[f"ai_{side.lower()}"]) for side in ("A", "B")}
        start = time.perf_counter()
        def progress(value):
            connection.send({"type": "progress", "value": value})
        record = play_game(config, players, index, progress)
        record["wall_seconds"] = time.perf_counter() - start
        connection.send({"type": "result", "value": record})
    except BaseException as exc:
        connection.send({"type": "error", "value": repr(exc)})
    finally:
        connection.close()


def run_game_isolated(config, index, progress=None):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_game_worker, args=(sender, config, index))
    try:
        process.start()
        sender.close()
        while True:
            if not receiver.poll(.25):
                if not process.is_alive():
                    raise RuntimeError(f"第 {index + 1} 局进程意外退出：{process.exitcode}")
                continue
            message = receiver.recv()
            if message["type"] == "progress":
                if progress is not None:
                    progress(message["value"])
            elif message["type"] == "result":
                return message["value"]
            else:
                raise RuntimeError(message["value"])
    finally:
        if process.pid is not None:
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join(2)
            process.close()
        receiver.close()
        sender.close()


def add_game(totals, record):
    totals["games"].append(record)
    totals["completed_games"] += 1
    if record["failures"]:
        totals["protocol_failures"] += 1
    if record["winner"] is None:
        totals["draws" if record["reason"] == "draw" else "void_games"] += 1
    for side, summary in totals["players"].items():
        color = record["colors"][side]
        summary["games_as_black" if color == 1 else "games_as_white"] += 1
        if record["winner"] == side:
            summary["wins"] += 1
            summary["wins_as_black" if color == 1 else "wins_as_white"] += 1
        elif record["winner"] is not None:
            summary["losses"] += 1
        summary["failures"] += sum(f["side"] == side for f in record["failures"])
        timing = record["timing"][side]
        summary["calls"] += timing["calls"]
        summary["total_seconds"] += timing["total_seconds"]
        summary["max_step_seconds"] = max(summary["max_step_seconds"], timing["max_seconds"])
        summary["average_step_seconds"] = summary["total_seconds"] / max(1, summary["calls"])
        summary["win_rate"] = summary["wins"] / totals["completed_games"]
    totals["average_plies"] = sum(g["plies"] for g in totals["games"]) / totals["completed_games"]


def benchmark(config, players):
    grid = [[0] * config["board"] for _ in range(config["board"])]
    for i in range(min(6, config["board"] - 1)):
        grid[i][i] = 1 if i % 2 == 0 else 2
        grid[i][i + 1] = 2 if i % 2 == 0 else 1
    results = []
    for side, player in players.items():
        random.seed(config["seed"])
        try:
            ai = player["class"](1, config["board"], config["win"])
        except Exception as exc:
            results.append({"name": config["name"], "side": side,
                            "error": "constructor", "message": repr(exc)})
            continue
        move, elapsed, error, message = call_move(ai, grid, None, config[f"time_{side.lower()}"])
        result = {"name": config["name"], "side": side, "player_id": 1,
                  "move": move, "elapsed": elapsed, "error": error, "message": message}
        stats = getattr(ai, "stats", None)
        if not error and isinstance(stats, dict):
            result["ai_stats"] = copy.deepcopy(stats)
        results.append(result)
        if error == "timeout":
            break
    return results


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.init_config:
        if args.init_config.suffix.lower() != ".json":
            parser.error("参数文件请使用 .json 后缀")
        save_json(args.init_config.resolve(), EXAMPLE_CONFIG)
        print("已生成参数文件：", args.init_config.resolve())
        return 0
    try:
        settings = load_settings(args)
        output = Path(settings["output"])
        if output.suffix.lower() != ".json":
            raise ValueError("结果文件请使用 .json 后缀")
        protected = [args.config.resolve()] if args.config else []
        if args.save_config:
            if args.save_config.suffix.lower() != ".json":
                raise ValueError("参数文件请使用 .json 后缀")
            protected.append(args.save_config.resolve())
        if output in protected:
            raise ValueError("参数文件与结果文件必须使用不同路径")
        loaded = [{side: load_player(config[f"ai_{side.lower()}"])
                   for side in ("A", "B")} for config in settings["experiments"]]
        if args.save_config:
            save_json(args.save_config.resolve(), settings)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    results = {"schema_version": 2, "status": "running", "config": settings,
               "total_games_requested": sum(c["games"] for c in settings["experiments"]),
               "total_games_completed": 0, "benchmark": [], "matches": []}
    if args.resume and output.exists():
        try:
            previous = json.loads(output.read_text(encoding="utf-8"))
            if previous.get("config") != settings:
                raise ValueError("断点续跑参数与保存结果不一致，请使用原配置")
            if len(previous["matches"]) > len(loaded):
                raise ValueError("保存的实验数量不合法")
            results["benchmark"] = previous.get("benchmark", [])
            for i, saved in enumerate(previous["matches"]):
                config = settings["experiments"][i]
                if len(saved["games"]) > config["games"]:
                    raise ValueError("已保存对局数超出配置")
                restored = empty_totals(config, loaded[i])
                for game_index, record in enumerate(saved["games"]):
                    if record["game"] != game_index + 1:
                        raise ValueError("保存的对局编号不连续")
                    add_game(restored, record)
                results["matches"].append(restored)
            results["total_games_completed"] = sum(m["completed_games"] for m in results["matches"])
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
    save_json(output, results)
    print("参数：", json.dumps(settings, ensure_ascii=False), flush=True)
    try:
        for case_index, (config, players) in enumerate(zip(settings["experiments"], loaded)):
            if settings["benchmark"] and case_index >= len(results["matches"]):
                measurements = benchmark(config, players)
                results["benchmark"].extend(measurements)
                if any(m["error"] == "timeout" for m in measurements):
                    results["status"] = "stopped_timeout"
                    save_json(output, results)
                    return 1
            if case_index < len(results["matches"]):
                totals = results["matches"][case_index]
            else:
                totals = empty_totals(config, players)
                results["matches"].append(totals)
            for index in range(totals["completed_games"], config["games"]):
                results["active_game"] = {"experiment": config["name"], "game": index + 1, "plies": 0}
                save_json(output, results)
                def progress(value):
                    results["active_game"].update(value)
                    save_json(output, results)
                record = run_game_isolated(config, index, progress)
                add_game(totals, record)
                results["total_games_completed"] += 1
                results.pop("active_game", None)
                save_json(output, results)
                print(f"{config['name']} {index + 1}/{config['games']} "
                      f"A黑={record['colors']['A'] == 1} "
                      f"赢家={record['winner'] or '-'} 原因={record['reason']} "
                      f"总落子={record['plies']}", flush=True)
            print("SUMMARY", json.dumps({k: v for k, v in totals.items() if k != "games"},
                                        ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        results["status"] = "interrupted"
        save_json(output, results)
        print("已中断；已完成的对局保存至：", output)
        return 130
    except Exception as exc:
        results.update(status="error", error=repr(exc))
        save_json(output, results)
        raise
    failures = sum(m["protocol_failures"] for m in results["matches"])
    failures += sum(bool(m["error"]) for m in results["benchmark"])
    results["status"] = "completed_with_failures" if failures else "completed"
    save_json(output, results)
    print("结果已保存：", output, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
