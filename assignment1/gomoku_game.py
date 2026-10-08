# -*- coding: utf-8 -*-
"""gomoku_game.py — BME1322 Assignment 1：五子棋棋局规则模块。

只负责棋盘、落子、胜负与和棋判定；不打印、不读取输入、不自动运行棋局。
棋盘取值：0=空位，1=黑棋（先手），2=白棋；坐标 (row, col) 均为零基。
"""

EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # 横、竖、两条斜线

MIN_BOARD_SIZE = 5
MAX_BOARD_SIZE = 15
MIN_WIN_LENGTH = 3


def _require_int(value, name):
    """校验 value 为非 bool 的 int，否则抛 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是 int，收到 {value!r}")
    return value


class GomokuGame:
    """五子棋棋局：维护棋盘、当前方、手数、胜者与结束标记。"""

    def __init__(self, board_size=15, win_length=5):
        self.board_size = _require_int(board_size, "board_size")
        self.win_length = _require_int(win_length, "win_length")
        if not MIN_BOARD_SIZE <= self.board_size <= MAX_BOARD_SIZE:
            raise ValueError(
                f"board_size 必须在 {MIN_BOARD_SIZE}..{MAX_BOARD_SIZE} 之间："
                f"{self.board_size}")
        if not MIN_WIN_LENGTH <= self.win_length <= self.board_size:
            raise ValueError(
                f"win_length 必须在 {MIN_WIN_LENGTH}..board_size 之间："
                f"{self.win_length}")

        self.board = [[EMPTY] * self.board_size for _ in range(self.board_size)]
        self.current_player = BLACK
        self.move_count = 0
        self.winner = None
        self.finished = False

    def play_move(self, row, col):
        """当前方在 (row, col) 落子，正常返回 None。

        非法落子（棋局已结束、坐标非 int、越界、目标非空）抛 ValueError，
        且棋局状态保持原样。
        """
        if self.finished:
            raise ValueError("棋局已结束，不能再落子")
        row = _require_int(row, "row")
        col = _require_int(col, "col")
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ValueError(f"落子越界：({row}, {col})")
        if self.board[row][col] != EMPTY:
            raise ValueError(f"目标位置已有棋子：({row}, {col})")

        player = self.current_player
        self.board[row][col] = player
        self.move_count += 1

        if self._has_line(row, col, player):
            self.winner = player
            self.finished = True
            return
        if self.move_count == self.board_size * self.board_size:
            self.winner = 0  # 满盘无胜者：和棋
            self.finished = True
            return
        self.current_player = 3 - player

    def _has_line(self, row, col, player):
        """以落子点为中心，判断四个方向是否连成 K 子及以上（含长连）。"""
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.board_size and 0 <= c < self.board_size \
                        and self.board[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= self.win_length:
                return True
        return False

