# -*- coding: utf-8 -*-
"""main.py — BME1322 Assignment 1：五子棋 CLI（人人 / 人机 / 机机三种模式）。

只使用标准库与现有的 GomokuGame；导入本模块不会启动对局或读取输入。
坐标一律为零基的 (row, col)。
"""

import argparse
import importlib.util
import itertools
import math
import sys
import threading
import time
from pathlib import Path

from gomoku_game import BLACK, EMPTY, WHITE, GomokuGame

STONE_CHAR = {EMPTY: ".", BLACK: "X", WHITE: "O"}
COLOR_NAME = {BLACK: "黑棋", WHITE: "白棋"}
MODE_CHOICES = ("hh", "ha", "aa")
MODE_DESC = {"hh": "人人对战", "ha": "人机对战", "aa": "机机对战"}
DEFAULT_AI_A = "gomoku_ai.py"
DEFAULT_AI_B = "random_ai.py"

_module_seq = itertools.count(1)


class StartupError(Exception):
    """启动期错误：AI 文件或协议接口不可用。"""


def build_parser():
    """构造命令行解析器（参数定义见 PLAN 第 1 节）。"""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="BME1322 Assignment 1 五子棋：hh 人人 / ha 人机 / aa 机机")
    parser.add_argument("--mode", choices=MODE_CHOICES, default="ha",
                        help="对战模式，默认 ha")
    parser.add_argument("--board", type=int, default=15,
                        help="棋盘边长 N，范围 5..15，默认 15")
    parser.add_argument("--win", type=int, default=5,
                        help="连珠数 K，范围 3..N，默认 5")
    parser.add_argument("--time", type=float, default=5.0,
                        help="每步时限（秒），正有限数，默认 5.0")
    parser.add_argument("--human", type=int, choices=(1, 2), default=1,
                        help="ha 模式中人类棋色（1 黑 / 2 白），默认 1；其他模式忽略")
    parser.add_argument("--ai-a", default=None,
                        help="AI 文件 A：ha 中唯一 AI、aa 中黑方 AI；默认同目录 gomoku_ai.py")
    parser.add_argument("--ai-b", default=None,
                        help="AI 文件 B：仅 aa 中作为白方 AI；默认同目录 random_ai.py")
    parser.add_argument("--quiet", action="store_true",
                        help="仅 aa 模式可用：隐藏过程棋盘，只输出终局摘要")
    return parser


def load_ai_class(path):
    """按文件路径加载 AI，返回 (GomokuAI 类, NAME 或 None)；失败抛 StartupError。"""
    if not Path(path).is_file():
        raise StartupError(f"AI 文件不存在：{path}")
    module_name = f"_cli_gomoku_ai_{next(_module_seq)}"
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise StartupError(f"无法加载 AI 文件：{path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    except StartupError:
        raise
    except BaseException as exc:  # 学生代码的任何异常都算启动失败
        raise StartupError(f"AI 模块导入失败：{path}（{exc!r}）") from exc
    ai_class = getattr(module, "GomokuAI", None)
    if not callable(ai_class):
        raise StartupError(f"AI 文件缺少可调用的 GomokuAI 类：{path}")
    if not callable(getattr(ai_class, "get_move", None)):
        raise StartupError(f"AI 的 GomokuAI 缺少 get_move 方法：{path}")
    name = getattr(module, "NAME", None)
    return ai_class, (str(name) if name else None)


def validate_ai_move(move, board):
    """校验 AI 返回的着法；合法返回 None，否则返回失败原因。"""
    if not isinstance(move, tuple) or len(move) != 2:
        return f"返回的不是长度为 2 的 tuple：{move!r}"
    row, col = move
    for value in (row, col):
        if isinstance(value, bool) or not isinstance(value, int):
            return f"坐标不是非 bool 的 int：{move!r}"
    size = len(board)
    if not (0 <= row < size and 0 <= col < size):
        return f"坐标越界：{move!r}"
    if board[row][col] != EMPTY:
        return f"目标位置已有棋子：{move!r}"
    return None


def format_board(board):
    """带零基行列编号的棋盘文本：空位 . ，黑棋 X ，白棋 O 。"""
    size = len(board)
    lines = ["    " + "".join(f"{col:>3}" for col in range(size))]
    for row in range(size):
        cells = "".join(f"{STONE_CHAR[cell]:>3}" for cell in board[row])
        lines.append(f"{row:>3} {cells}")
    return "\n".join(lines)


class _AiPlayer:
    """一个 AI 棋手：持有实例与上一手，并用 daemon 线程保护每次调用。"""

    def __init__(self, ai_class, name, color, board_size, win_length):
        self.name = name
        self.color = color
        self.label = f"AI({name})" if name else f"AI-{COLOR_NAME[color]}"
        self.instance = ai_class(color, board_size, win_length)

    def request_move(self, board, opponent_last_move, time_limit):
        """返回 (move, None)；失败或超时返回 (None, 原因)，不等待超时线程。"""
        holder = {}

        def target():
            try:
                holder["move"] = self.instance.get_move(
                    [row[:] for row in board], opponent_last_move, time_limit)
            except BaseException as exc:  # AI 的任何异常都按协议违规处理
                holder["error"] = exc
            finally:
                holder["finished_at"] = time.perf_counter()

        thread = threading.Thread(target=target, daemon=True)
        deadline = time.perf_counter() + time_limit
        thread.start()
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            thread.join(remaining)
            if not thread.is_alive():
                break
        finished_at = holder.get("finished_at")
        if (thread.is_alive() or finished_at is None
                or finished_at > deadline):
            return None, f"{self.label} 超时（超过 {time_limit:g} 秒），判负"
        if "error" in holder:
            return None, f"{self.label} 抛出异常：{holder['error']!r}，判负"
        move = holder.get("move")
        reason = validate_ai_move(move, board)
        if reason is not None:
            return None, f"{self.label} 非法落子（{reason}），判负"
        return move, None


def _default_ai_path(filename):
    """默认 AI 路径：以本文件所在目录定位，不依赖当前工作目录。"""
    return Path(__file__).resolve().parent / filename


def _create_ai_player(ai_class, name, color, board_size, win_length):
    """创建 AI 实例；构造异常时返回 (None, 原因)。"""
    try:
        return _AiPlayer(ai_class, name, color, board_size, win_length), None
    except BaseException as exc:
        return None, f"{COLOR_NAME[color]}的 AI 构造失败：{exc!r}，判负"


def _describe_sides(args, players):
    """按棋色描述双方（NAME 可缺省；双方同名也不影响显示与胜负）。"""
    parts = []
    for color in (BLACK, WHITE):
        if color in players:
            parts.append(f"{COLOR_NAME[color]}：{players[color].label}")
        elif args.mode == "hh" or color == args.human:
            parts.append(f"{COLOR_NAME[color]}：人类")
        else:
            parts.append(f"{COLOR_NAME[color]}：AI（初始化失败）")
    return "；".join(parts)


def _read_human_move(color, board):
    """读取人类着法；返回 (row, col)，或 None 表示退出 / EOF / Ctrl+C。"""
    size = len(board)
    while True:
        try:
            raw = input(f"轮到{COLOR_NAME[color]}（人类）：请输入 row col"
                        f"（零基，q 退出）> ")
        except EOFError:
            print("输入已结束（EOF）。棋局未结束，已退出。")
            return None
        except KeyboardInterrupt:
            print("\n收到中断。棋局未结束，已退出。")
            return None
        text = (raw or "").strip()
        if text.lower() in ("q", "quit"):
            print("收到退出指令。棋局未结束，已退出。")
            return None
        parts = text.split()
        if len(parts) != 2:
            print("输入格式错误：请给出两个用空白分隔的整数 row col，或输入 q 退出。")
            continue
        try:
            row, col = int(parts[0]), int(parts[1])
        except ValueError:
            print("输入格式错误：row 与 col 必须是整数。")
            continue
        if not (0 <= row < size and 0 <= col < size):
            print(f"坐标越界：row 与 col 都必须在 0..{size - 1} 之间。")
            continue
        if board[row][col] != EMPTY:
            print("该位置已有棋子，请重新输入。")
            continue
        return (row, col)


def _print_result(game, failure, args):
    """输出终局摘要，返回退出码 0。"""
    if failure is not None:
        loser, reason = failure
        print(reason)
        print(f"判负：{COLOR_NAME[loser]}；{COLOR_NAME[3 - loser]}获胜。"
              f"合法落子总数：{game.move_count}。")
        return 0
    if game.winner == 0:
        print(f"和棋（棋盘已满）。合法落子总数：{game.move_count}。")
    else:
        print(f"{COLOR_NAME[game.winner]}获胜（连成 {args.win} 子或以上）。"
              f"合法落子总数：{game.move_count}。")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not 5 <= args.board <= 15:
        parser.error("--board 必须在 5..15 之间")
    if not 3 <= args.win <= args.board:
        parser.error("--win 必须在 3..board 之间")
    if not math.isfinite(args.time) or args.time <= 0:
        parser.error("--time 必须是正的有限秒数（不接受 NaN / Inf）")
    if args.quiet and args.mode != "aa":
        parser.error("--quiet 仅在 aa（机机）模式下可用")

    ai_a_path = Path(args.ai_a) if args.ai_a else _default_ai_path(DEFAULT_AI_A)
    ai_b_path = Path(args.ai_b) if args.ai_b else _default_ai_path(DEFAULT_AI_B)

    loaded = {}
    try:
        if args.mode != "hh":  # hh 不加载 AI
            loaded["a"] = load_ai_class(ai_a_path)
        if args.mode == "aa":
            loaded["b"] = load_ai_class(ai_b_path)
    except StartupError as exc:
        print(f"启动错误：{exc}", file=sys.stderr)
        return 2

    game = GomokuGame(args.board, args.win)
    players = {}
    last_moves = {BLACK: None, WHITE: None}
    failure = None

    if args.mode == "ha":
        ai_color = 3 - args.human
        player, error = _create_ai_player(loaded["a"][0], loaded["a"][1],
                                          ai_color, args.board, args.win)
        if error:
            failure = (ai_color, error)
        else:
            players[ai_color] = player
    elif args.mode == "aa":
        for key, color in (("a", BLACK), ("b", WHITE)):
            player, error = _create_ai_player(loaded[key][0], loaded[key][1],
                                              color, args.board, args.win)
            if error:
                if failure is None:
                    failure = (color, error)
            else:
                players[color] = player

    if not args.quiet:
        print(f"模式：{MODE_DESC[args.mode]}；棋盘 {args.board}×{args.board}；"
              f"连珠 {args.win} 子；每步限时 {args.time:g} 秒。")
        print(_describe_sides(args, players))
        print(format_board(game.board))

    try:
        while not game.finished and failure is None:
            color = game.current_player
            if color in players:
                player = players[color]
                move, error = player.request_move(game.board,
                                                  last_moves[3 - color], args.time)
                if error is not None:
                    failure = (color, error)
                    break
                game.play_move(move[0], move[1])
                last_moves[color] = move
                if not args.quiet:
                    print(f"{COLOR_NAME[color]}（{player.label}，"
                          f"{STONE_CHAR[color]}）落子 -> ({move[0]}, {move[1]})")
                    print(format_board(game.board))
            else:
                move = _read_human_move(color, game.board)
                if move is None:
                    return 0
                game.play_move(move[0], move[1])
                last_moves[color] = move
                if not args.quiet:
                    print(f"{COLOR_NAME[color]}（人类，{STONE_CHAR[color]}）"
                          f"落子 -> ({move[0]}, {move[1]})")
                    print(format_board(game.board))
    except KeyboardInterrupt:
        print("\n棋局未结束，已退出。")
        return 0

    return _print_result(game, failure, args)


if __name__ == "__main__":
    raise SystemExit(main())

