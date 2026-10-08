# -*- coding: utf-8 -*-
"""gomoku_ai.py — BME1322 Assignment 1：MiniMax + Alpha-Beta 五子棋 AI。

固定方案：候选筛选（切比雪夫半径 2）→ 战术优先（一步胜 / 一步必防）→ 窗口评估
→ MiniMax + Alpha-Beta 迭代加深（深度 1..4），带 0.9 * time_limit 内部截止时间。

只依赖标准库，可独立加载：不导入 gomoku_game.py、arena.py 或 random_ai.py。
棋盘约定：N×N 列表的列表，0=空位，1=黑棋，2=白棋；AI 以 player_id 作为自己的棋子编号。
"""

import math
import time

NAME = 'minimax'

EMPTY = 0
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # 横、竖、两条斜线
MAX_DEPTH = 4
CANDIDATE_RADIUS = 2
MAX_CANDIDATES = 12
BUDGET_RATIO = 0.9


class _Timeout(Exception):
    """内部超时信号：只在搜索内部传播，不会从 get_move 抛出。"""


def _require_int(value, name):
    """校验 value 为非 bool 的 int，否则抛 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是 int，收到 {value!r}")
    return value


def _require_time_limit(value):
    """校验 time_limit 为正的有限 int/float（bool 不接受），返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"time_limit 必须是正数，收到 {value!r}")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"time_limit 必须是正的有限数，收到 {value!r}")
    return seconds


class GomokuAI:
    """按固定方案实现的五子棋 AI。"""

    def __init__(self, player_id, board_size, win_length):
        self.player_id = _require_int(player_id, "player_id")
        if self.player_id not in (1, 2):
            raise ValueError(f"player_id 必须是 1 或 2，收到 {player_id!r}")
        self.board_size = _require_int(board_size, "board_size")
        if self.board_size < 3:
            raise ValueError(f"board_size 必须 >= 3，收到 {board_size!r}")
        self.win_length = _require_int(win_length, "win_length")
        if not 3 <= self.win_length <= self.board_size:
            raise ValueError(
                f"win_length 必须在 3..board_size 之间，收到 {win_length!r}")

        self.opponent = 3 - self.player_id
        self.win_score = (10 ** (self.win_length + 3)
                          * self.board_size * self.board_size)
        self._grid = None
        self._near = None
        self._remaining = 0
        self._deadline = None

    # ---------------------------------------------------------------- 公开接口

    def get_move(self, board, last_opponent_move, time_limit):
        """返回一个合法空位 (row, col)；超时用内部信号退出并返回兜底着法。

        last_opponent_move 被忽略（以当前 board 为准）；输入非法或棋盘已满抛 ValueError。
        """
        limit = _require_time_limit(time_limit)
        start = time.perf_counter()
        self._deadline = start + BUDGET_RATIO * limit

        self._grid = self._validated_copy(board)
        size = self.board_size
        remaining = sum(1 for row in self._grid for cell in row if cell == EMPTY)
        self._remaining = remaining
        fallback = self._first_empty()
        if remaining == size * size:
            self._deadline = None
            return (size // 2, size // 2)

        self._build_near()
        best = None
        try:
            candidates = self._candidates()
            wins = self._winning_moves(self.player_id, candidates)
            if wins:
                best = self._pick_position(wins)
            else:
                threats = self._winning_moves(self.opponent, candidates)
                if threats:
                    fallback = self._pick_position(threats)
                    moves = self._sorted_positions(threats)
                else:
                    moves = self._rank(self.player_id, candidates)
                for depth in range(1, MAX_DEPTH + 1):
                    _score, move = self._search_root(depth, moves)
                    if move is None:
                        break
                    best = move
        except _Timeout:  # 未完整结束的层被丢弃，保留上一个完整层的结果
            pass

        if best is None or self._grid[best[0]][best[1]] != EMPTY:
            best = fallback
        if self._grid[best[0]][best[1]] != EMPTY:
            best = self._first_empty()
        self._deadline = None
        return best

    # ---------------------------------------------------------------- 输入校验

    def _validated_copy(self, board):
        size = self.board_size
        if not isinstance(board, list) or len(board) != size:
            raise ValueError(f"board 必须是 {size} 行的列表")
        grid = []
        empties = 0
        for row in board:
            if not isinstance(row, list) or len(row) != size:
                raise ValueError(f"board 的每一行都必须是长度为 {size} 的列表")
            copied = []
            for cell in row:
                if isinstance(cell, bool) or not isinstance(cell, int) \
                        or cell not in (EMPTY, 1, 2):
                    raise ValueError(f"board 元素必须是 0/1/2 的 int，收到 {cell!r}")
                copied.append(cell)
                if cell == EMPTY:
                    empties += 1
            grid.append(copied)
        if empties == 0:
            raise ValueError("棋盘已满，没有合法着法")
        return grid

    def _first_empty(self):
        grid = self._grid
        for row in range(self.board_size):
            grow = grid[row]
            for col in range(self.board_size):
                if grow[col] == EMPTY:
                    return (row, col)
        raise ValueError("棋盘已满，没有合法着法")

    def _out_of_time(self):
        if self._deadline is None:
            return False
        return time.perf_counter() >= self._deadline


    # ---------------------------------------------------------------- 棋盘与候选

    def _build_near(self):
        """统计每个格子半径 2 范围内的棋子数，用于快速生成候选。"""
        size = self.board_size
        radius = CANDIDATE_RADIUS
        near = [[0] * size for _ in range(size)]
        for row in range(size):
            grow = self._grid[row]
            for col in range(size):
                if grow[col] == EMPTY:
                    continue
                for r in range(max(0, row - radius), min(size, row + radius + 1)):
                    nrow = near[r]
                    for c in range(max(0, col - radius), min(size, col + radius + 1)):
                        nrow[c] += 1
        self._near = near

    def _place(self, row, col, player):
        self._grid[row][col] = player
        self._remaining -= 1
        self._bump_near(row, col, 1)

    def _undo(self, row, col):
        self._grid[row][col] = EMPTY
        self._remaining += 1
        self._bump_near(row, col, -1)

    def _bump_near(self, row, col, delta):
        size = self.board_size
        radius = CANDIDATE_RADIUS
        near = self._near
        for r in range(max(0, row - radius), min(size, row + radius + 1)):
            nrow = near[r]
            for c in range(max(0, col - radius), min(size, col + radius + 1)):
                nrow[c] += delta

    def _candidates(self):
        """距任一已有棋子切比雪夫距离不超过 2 的空位；结果为空时退化为全部空位。"""
        size = self.board_size
        grid = self._grid
        near = self._near
        candidates = []
        for row in range(size):
            if self._out_of_time():
                raise _Timeout()
            grow = grid[row]
            nrow = near[row]
            for col in range(size):
                if grow[col] == EMPTY and nrow[col] > 0:
                    candidates.append((row, col))
        if not candidates:
            for row in range(size):
                grow = grid[row]
                for col in range(size):
                    if grow[col] == EMPTY:
                        candidates.append((row, col))
        return candidates

    # ---------------------------------------------------------------- 战术与胜负

    def _makes_line(self, row, col, player):
        """该位置是否为 player 连成 K 子及以上（含长连）。"""
        size = self.board_size
        grid = self._grid
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                r = row + sign * dr
                c = col + sign * dc
                while 0 <= r < size and 0 <= c < size and grid[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= self.win_length:
                return True
        return False

    def _winning_moves(self, player, moves):
        """moves 中让 player 一步成 K 连的着法（在未截断的候选集合上检查）。"""
        winners = []
        for row, col in moves:
            if self._out_of_time():
                raise _Timeout()
            self._place(row, col, player)
            try:
                if self._makes_line(row, col, player):
                    winners.append((row, col))
            finally:
                self._undo(row, col)
        return winners

    # ---------------------------------------------------------------- 评估与排序

    def _evaluate(self):
        """从 AI 视角累计所有连续 K 格窗口：仅 AI 棋子 +10**m，仅对手棋子 -10**m。"""
        size = self.board_size
        win_length = self.win_length
        me = self.player_id
        opponent = self.opponent
        grid = self._grid
        total = 0
        for dr, dc in DIRECTIONS:
            for row in range(size):
                if self._out_of_time():
                    raise _Timeout()
                for col in range(size):
                    end_row = row + dr * (win_length - 1)
                    end_col = col + dc * (win_length - 1)
                    if not (0 <= end_row < size and 0 <= end_col < size):
                        continue
                    mine = 0
                    theirs = 0
                    r, c = row, col
                    for _ in range(win_length):
                        cell = grid[r][c]
                        if cell == me:
                            mine += 1
                        elif cell == opponent:
                            theirs += 1
                        r += dr
                        c += dc
                    if mine and theirs:
                        continue
                    if mine:
                        total += 10 ** mine
                    elif theirs:
                        total -= 10 ** theirs
        return total

    def _distance(self, row, col):
        """到棋盘中心的平方距离（放大为整数，保证同分排序稳定）。"""
        offset = self.board_size - 1
        return (2 * row - offset) ** 2 + (2 * col - offset) ** 2

    def _pick_position(self, moves):
        return min(moves, key=lambda move: (self._distance(move[0], move[1]),
                                            move[0], move[1]))

    def _sorted_positions(self, moves):
        return sorted(moves, key=lambda move: (self._distance(move[0], move[1]),
                                               move[0], move[1]))

    def _rank(self, player, moves):
        """模拟落子后按窗口评分排序：AI 节点降序、对手节点升序，仅取前 12 个。"""
        scored = []
        for row, col in moves:
            if self._out_of_time():
                raise _Timeout()
            self._place(row, col, player)
            try:
                score = self._evaluate()
            finally:
                self._undo(row, col)
            scored.append((score, row, col))
        if player == self.player_id:
            scored.sort(key=lambda item: (-item[0], self._distance(item[1], item[2]),
                                          item[1], item[2]))
        else:
            scored.sort(key=lambda item: (item[0], self._distance(item[1], item[2]),
                                          item[1], item[2]))
        return [(row, col) for _score, row, col in scored[:MAX_CANDIDATES]]

    # ---------------------------------------------------------------- 搜索

    def _search_root(self, depth, moves):
        alpha = -2 * self.win_score
        beta = 2 * self.win_score
        best_score = None
        best_move = None
        for row, col in moves:
            if self._out_of_time():
                raise _Timeout()
            self._place(row, col, self.player_id)
            try:
                score = self._search(self.opponent, depth - 1, alpha, beta,
                                     row, col, self.player_id)
            finally:
                self._undo(row, col)
            if best_score is None or score > best_score:
                best_score = score
                best_move = (row, col)
            if best_score > alpha:
                alpha = best_score
        return best_score, best_move

    def _search(self, player, depth, alpha, beta, last_row, last_col, last_player):
        if self._out_of_time():
            raise _Timeout()
        if self._makes_line(last_row, last_col, last_player):
            return self.win_score if last_player == self.player_id else -self.win_score
        if self._remaining == 0:
            return 0
        if depth <= 0:
            return self._evaluate()

        candidates = self._candidates()
        winners = self._winning_moves(player, candidates)
        if winners:
            moves = self._sorted_positions(winners)
        else:
            threats = self._winning_moves(3 - player, candidates)
            if threats:
                moves = self._sorted_positions(threats)
            else:
                moves = self._rank(player, candidates)

        if player == self.player_id:
            best = -2 * self.win_score
            for row, col in moves:
                if self._out_of_time():
                    raise _Timeout()
                self._place(row, col, player)
                try:
                    score = self._search(self.opponent, depth - 1, alpha, beta,
                                         row, col, player)
                finally:
                    self._undo(row, col)
                if score > best:
                    best = score
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best

        best = 2 * self.win_score
        for row, col in moves:
            if self._out_of_time():
                raise _Timeout()
            self._place(row, col, player)
            try:
                score = self._search(self.player_id, depth - 1, alpha, beta,
                                     row, col, player)
            finally:
                self._undo(row, col)
            if score < best:
                best = score
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best

