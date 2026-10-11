# -*- coding: utf-8 -*-
"""广义五子棋 V3：独立标准库实现的限时 Minimax + Alpha-Beta。

使用增量 K 格窗口评估；精确维护一步胜点、制造双胜点的着法。
候选分别保留进攻、防守和双威胁防御点，评分直接计算局部窗口变化。
迭代加深配合置换表；叶子进行最多四步的强制战术延伸。
截断搜索的胜负分不会导致提前停止。N/K 均来自构造参数。
"""

import math
import random
import time

NAME = "minimax-v3"
EMPTY = 0
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
CANDIDATE_RADIUS = 2
ROOT_CANDIDATES = 20
INNER_CANDIDATES = 16
FAST_ROOT_CANDIDATES = 16
FAST_INNER_CANDIDATES = 12
QUIET_FORCE_LIMIT = 4
MAX_DEPTH = 8
TACTICAL_EXTENSION = 4
BUDGET_RATIO = 0.9
MAX_TT_ENTRIES = 60000
EXACT, LOWERBOUND, UPPERBOUND = 0, 1, 2


class _Timeout(Exception):
    """内部限时退出；调用方不会收到这个异常。"""


def _require_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是非 bool 的 int")
    return value


def _require_time_limit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("time_limit 必须是正的有限数")
    try:
        seconds = float(value)
    except OverflowError as exc:
        raise ValueError("time_limit 超出可表示范围") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("time_limit 必须是正的有限数")
    return seconds


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id = _require_int(player_id, "player_id")
        self.board_size = _require_int(board_size, "board_size")
        self.win_length = _require_int(win_length, "win_length")
        if player_id not in (1, 2):
            raise ValueError("player_id 必须是 1 或 2")
        if board_size < 3 or not 3 <= win_length <= board_size:
            raise ValueError("必须满足 board_size >= 3 且 3 <= win_length <= board_size")
        self.opponent = 3 - player_id
        self.win_score = 10 ** (win_length + 3) * board_size * board_size
        self._weights = [0] + [10 ** i for i in range(1, win_length + 1)]
        self._full_mask = (1 << win_length) - 1
        self._precompute_geometry()
        # 局部随机发生器仅用于哈希，不使用也不扰动全局随机状态。
        rng = random.Random((board_size << 16) ^ win_length ^ 0xB1322)
        self._zobrist = [(0, rng.getrandbits(128), rng.getrandbits(128))
                         for _ in range(board_size * board_size)]
        self._deadline = None
        self._tt = {}
        self._use_tt = True
        self.stats = self._new_stats()

    @staticmethod
    def _new_stats():
        return {"completed_depth": 0, "nodes": 0, "cutoffs": 0,
                "tt_hits": 0, "tt_stores": 0, "extensions": 0,
                "ranked_moves": 0, "timed_out": False, "elapsed": 0.0,
                "reason": "fallback", "root_candidates": 0,
                "protected_candidates": 0, "forcing_nodes": 0,
                "iterations": []}

    def _precompute_geometry(self):
        n, k = self.board_size, self.win_length
        self._windows = []
        self._cell_windows = [[] for _ in range(n * n)]
        self._neighbors = []
        self._positions = [divmod(p, n) for p in range(n * n)]
        self._distances = [(2 * r - n + 1) ** 2 + (2 * c - n + 1) ** 2
                           for r, c in self._positions]
        for dr, dc in DIRECTIONS:
            for r in range(n):
                for c in range(n):
                    # 每个方向只从整条线的起点开始，避免重复枚举。
                    if 0 <= r - dr < n and 0 <= c - dc < n:
                        continue
                    line, rr, cc = [], r, c
                    while 0 <= rr < n and 0 <= cc < n:
                        line.append(rr * n + cc)
                        rr, cc = rr + dr, cc + dc
                    if len(line) < k:
                        continue
                    for start in range(len(line) - k + 1):
                        cells = tuple(line[start:start + k])
                        wid = len(self._windows)
                        self._windows.append(cells)
                        for offset, p in enumerate(cells):
                            self._cell_windows[p].append((wid, 1 << offset))
        for r, c in self._positions:
            self._neighbors.append(tuple(
                rr * n + cc
                for rr in range(max(0, r - CANDIDATE_RADIUS),
                                min(n, r + CANDIDATE_RADIUS + 1))
                for cc in range(max(0, c - CANDIDATE_RADIUS),
                                min(n, c + CANDIDATE_RADIUS + 1))))

    def get_move(self, board, last_opponent_move, time_limit):
        limit = _require_time_limit(time_limit)
        start = time.perf_counter()
        self.stats = self._new_stats()
        self._tt = {}  # 每步清空；本次迭代之间复用，mate 距离属于当前根。
        self._deadline = start + BUDGET_RATIO * limit
        self._root_limit = FAST_ROOT_CANDIDATES if limit < 1 else ROOT_CANDIDATES
        self._inner_limit = FAST_INNER_CANDIDATES if limit < 1 else INNER_CANDIDATES
        best = None
        try:
            self._load_board(board)
            fallback = min(self._empties, key=self._position_key)
            self._fallback = fallback
            if self._remaining == self.board_size ** 2:
                best = (self.board_size // 2) * self.board_size + self.board_size // 2
                self.stats["reason"] = "opening"
            else:
                self._check_time()
                wins = self._winning_points(self.player_id)
                if wins:
                    best = min(wins, key=self._position_key)
                    self.stats["reason"] = "immediate-win"
                else:
                    threats = self._winning_points(self.opponent)
                    if threats:
                        # 唯一必防点没有其他可行选择；多个点无法一步全部阻挡。
                        best = min(threats, key=self._position_key)
                        self._fallback = best
                        self.stats["reason"] = ("forced-block" if len(threats) == 1
                                                else "unavoidable-loss")
                    elif self._forks[self.player_id]:
                        # 此时对手没有一步胜点：双胜点保证本方三步内获胜。
                        best = min(self._forks[self.player_id], key=self._position_key)
                        self.stats["reason"] = "forced-fork"
                    else:
                        candidates = self._candidates()
                        self._fallback = min(candidates, key=self._position_key)
                        moves = self._rank(self.player_id, candidates, root=True)
                        for depth in range(1, min(MAX_DEPTH, self._remaining) + 1):
                            self._check_time()
                            ordered = self._prefer(moves, best)
                            score, move = self._search_root(depth, ordered)
                            best = move  # 只有完整根搜索返回才提交结果。
                            self.stats["completed_depth"] = depth
                            self.stats["reason"] = "search"
                            self.stats["iterations"].append({
                                "depth": depth, "score": score,
                                "move": list(self._positions[move]),
                                "nodes": self.stats["nodes"],
                                "seconds": time.perf_counter() - start})
                            # 候选树已截断，搜索胜负分不能视为全局证明。
        except _Timeout:
            self.stats["timed_out"] = True
        finally:
            self._deadline = None
            self.stats["elapsed"] = time.perf_counter() - start
        if best is None or self._cells[best] != EMPTY:
            best = self._fallback
        return self._positions[best]

    def _load_board(self, board):
        """校验并复制外部棋盘，初始化全部增量状态。

        初始化不会中途抛超时，保证极短预算下也有完整合法状态可返回。
        它只在每步开始执行一次；作业 N<=15 时开销很小。
        """
        n = self.board_size
        if not isinstance(board, list) or len(board) != n:
            raise ValueError(f"board 必须是 {n} 行的二维列表")
        grid = []
        for row in board:
            if not isinstance(row, list) or len(row) != n:
                raise ValueError(f"board 每行必须是长度 {n} 的列表")
            for cell in row:
                if isinstance(cell, bool) or not isinstance(cell, int) or cell not in (0, 1, 2):
                    raise ValueError("board 元素必须是非 bool 的 0/1/2 整数")
            grid.append(row[:])
        cells = [cell for row in grid for cell in row]
        empties = {p for p, cell in enumerate(cells) if cell == EMPTY}
        if not empties:
            raise ValueError("棋盘已满，没有合法着法")
        self._grid, self._cells, self._empties = grid, cells, empties
        self._remaining = len(empties)
        self._near = [0] * (n * n)
        self._hash = 0
        self._bits = [0, 0, 0]
        for p, player in enumerate(cells):
            if player:
                self._hash ^= self._zobrist[p][player]
                self._bits[player] |= 1 << p
                for q in self._neighbors[p]:
                    self._near[q] += 1
        self._masks = [[0, 0, 0] for _ in self._windows]
        self._window_scores = [0] * len(self._windows)
        self._threat_refs = [[0] * (n * n) for _ in range(3)]
        self._threats = [set(), set(), set()]
        self._fork_refs = [[{} for _ in range(n * n)] for _ in range(3)]
        self._forcing = [set(), set(), set()]
        self._forks = [set(), set(), set()]
        self._base_score = 0
        for wid, window in enumerate(self._windows):
            masks = self._masks[wid]
            for offset, p in enumerate(window):
                if cells[p]:
                    masks[cells[p]] |= 1 << offset
            score = self._window_value(masks[1], masks[2])
            self._window_scores[wid] = score
            self._base_score += score
            self._change_threat(wid, masks[1], masks[2], 1)
            self._change_future(wid, masks[1], masks[2], 1)
        self._root_remaining = self._remaining

    def _window_value(self, black, white):
        if black and white:
            return 0
        value = self._weights[black.bit_count()] - self._weights[white.bit_count()]
        return value if self.player_id == 1 else -value

    def _change_threat(self, wid, black, white, delta):
        """纯 K-1 子窗口唯一空位即获胜点，引用计数去除重叠窗口重复。"""
        if black and white:
            return
        occupied = black or white
        if occupied.bit_count() != self.win_length - 1:
            return
        player = 1 if black else 2
        missing = self._full_mask ^ occupied
        p = self._windows[wid][missing.bit_length() - 1]
        refs = self._threat_refs[player]
        refs[p] += delta
        if refs[p]:
            self._threats[player].add(p)
        else:
            self._threats[player].discard(p)

    def _change_future(self, wid, black, white, delta):
        """纯 K-2 子窗口的两个空位互为未来胜点。

        refs[p][q] 统计在 p 落子后产生胜点 q 的窗口数；同一个胜点
        无论出现多少窗口都只计一次。至少两个不同 q 就是真正的双威胁。
        连续和跳连采用同一规则，不写死五连棋型。
        """
        if black and white:
            return
        occupied = black or white
        if occupied.bit_count() != self.win_length - 2:
            return
        player = 1 if black else 2
        missing = self._full_mask ^ occupied
        bit = missing & -missing
        p = self._windows[wid][bit.bit_length() - 1]
        q = self._windows[wid][(missing ^ bit).bit_length() - 1]
        for a, b in ((p, q), (q, p)):
            refs = self._fork_refs[player][a]
            count = refs.get(b, 0) + delta
            if count:
                refs[b] = count
            else:
                del refs[b]
            if refs:
                self._forcing[player].add(a)
            else:
                self._forcing[player].discard(a)
            if len(refs) >= 2:
                self._forks[player].add(a)
            else:
                self._forks[player].discard(a)

    def _set_cell(self, p, player):
        """原子式维护状态；此函数内部不检查时间，撤销始终能完成。"""
        old = self._cells[p]
        moving = player or old
        adding = player != EMPTY
        for wid, bit in self._cell_windows[p]:
            masks = self._masks[wid]
            self._change_threat(wid, masks[1], masks[2], -1)
            self._change_future(wid, masks[1], masks[2], -1)
            self._base_score -= self._window_scores[wid]
            masks[moving] ^= bit
            score = self._window_value(masks[1], masks[2])
            self._window_scores[wid] = score
            self._base_score += score
            self._change_threat(wid, masks[1], masks[2], 1)
            self._change_future(wid, masks[1], masks[2], 1)
        self._cells[p] = player
        r, c = self._positions[p]
        self._grid[r][c] = player
        self._hash ^= self._zobrist[p][moving]
        self._bits[moving] ^= 1 << p
        delta = 1 if adding else -1
        self._remaining -= delta
        if adding:
            self._empties.remove(p)
        else:
            self._empties.add(p)
        for q in self._neighbors[p]:
            self._near[q] += delta

    def _place(self, p, player):
        self._set_cell(p, player)

    def _undo(self, p):
        self._set_cell(p, EMPTY)

    def _check_time(self):
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _Timeout()

    def _position_key(self, p):
        return self._distances[p], p

    def _winning_points(self, player):
        # 返回独立快照，递归落子会修改内部集合。
        return sorted(self._threats[player], key=self._position_key)

    def _candidates(self):
        self._check_time()
        moves = [p for p in self._empties if self._near[p] > 0]
        return sorted(moves or self._empties, key=self._position_key)

    def _evaluate(self):
        """与 V1 同尺度的窗口评分；明确胜负由精确战术检查处理。"""
        self._check_time()
        bound = self.win_score // 2
        return max(-bound, min(bound, self._base_score))

    def _move_gains(self, p, player):
        """直接计算受影响窗口的攻防收益，不改动棋盘或增量索引。"""
        sign = 1 if player == self.player_id else -1
        attack = defense = 0
        for wid, bit in self._cell_windows[p]:
            masks = self._masks[wid]
            old = self._window_scores[wid]
            black, white = masks[1], masks[2]
            own = self._window_value(black | bit, white) if player == 1 else self._window_value(black, white | bit)
            other = self._window_value(black, white | bit) if player == 1 else self._window_value(black | bit, white)
            attack += sign * (own - old)
            defense += sign * (old - other)
        return attack, defense

    def _rank(self, player, moves, root=False):
        """分别保留进攻、防守；所有双威胁着法和相关防御点不截断。"""
        scored = {}
        attack_order, defense_order = [], []
        best_key = None
        for p in moves:
            self._check_time()
            attack, defense = self._move_gains(p, player)
            key = (-attack - defense, self._distances[p], p)
            scored[p] = key
            attack_order.append((-attack, self._distances[p], p))
            defense_order.append((-defense, self._distances[p], p))
            self.stats["ranked_moves"] += 1
            if root and (best_key is None or key < best_key):
                best_key, self._fallback = key, p
        attack_order.sort()
        defense_order.sort()
        joint_order = sorted(scored, key=scored.get)
        limit = (getattr(self, "_root_limit", ROOT_CANDIDATES) if root else
                 getattr(self, "_inner_limit", INNER_CANDIDATES))
        # 攻防分别保留，不让联合分数挤掉单侧关键走法。
        selected = {item[2] for item in attack_order[:limit // 2]}
        selected.update(item[2] for item in defense_order[:limit // 2])
        for p in joint_order:
            if len(selected) >= limit:
                break
            selected.add(p)
        protected = set(self._forks[player])
        for p in self._forks[3 - player]:
            protected.add(p)
            protected.update(self._fork_refs[3 - player][p])
        protected.intersection_update(scored)
        selected.update(protected)
        result = sorted(selected, key=scored.get)
        if root:
            self.stats["root_candidates"] = len(result)
            self.stats["protected_candidates"] = len(protected)
        return result

    @staticmethod
    def _prefer(moves, preferred):
        if preferred is None or preferred not in moves:
            return list(moves)
        return [preferred] + [p for p in moves if p != preferred]

    def _makes_line(self, p, player):
        return any(self._masks[wid][player] == self._full_mask
                   for wid, _ in self._cell_windows[p])

    def _mate(self, winner, ply):
        return self.win_score - ply if winner == self.player_id else -self.win_score + ply

    def _search_root(self, depth, moves):
        alpha, beta = -2 * self.win_score, 2 * self.win_score
        best_score, best_move = alpha, moves[0]
        for p in moves:
            self._check_time()
            self._place(p, self.player_id)
            try:
                score = self._search(self.opponent, depth - 1, alpha, beta,
                                     p, self.player_id, 1, TACTICAL_EXTENSION)
            finally:
                self._undo(p)
            if score > best_score:
                best_score, best_move = score, p
            alpha = max(alpha, best_score)
        self._check_time()
        return best_score, best_move

    def _probe(self, player, depth, extension, alpha, beta):
        if not self._use_tt:
            return None, alpha, beta, None
        entry = self._tt.get((self._hash, player, extension))
        if entry is None or entry[0:2] != (self._bits[1], self._bits[2]):
            return None, alpha, beta, None
        self.stats["tt_hits"] += 1
        _, _, stored_depth, score, flag, move = entry
        if stored_depth < depth:
            return None, alpha, beta, move
        if flag == EXACT:
            return score, alpha, beta, move
        if flag == LOWERBOUND:
            alpha = max(alpha, score)
        else:
            beta = min(beta, score)
        return (score if alpha >= beta else None), alpha, beta, move

    def _store(self, player, depth, extension, score, flag, move):
        if not self._use_tt:
            return
        key = (self._hash, player, extension)
        old = self._tt.get(key)
        if old is not None and old[0:2] == (self._bits[1], self._bits[2]):
            if old[2] > depth or (old[2] == depth and old[4] == EXACT and flag != EXACT):
                return
        elif len(self._tt) >= MAX_TT_ENTRIES:
            return
        self._tt[key] = (self._bits[1], self._bits[2], depth, score, flag, move)
        self.stats["tt_stores"] += 1

    def _search(self, player, depth, alpha, beta, last_move, last_player,
                ply, extension):
        self._check_time()
        self.stats["nodes"] += 1
        if last_move is not None and self._makes_line(last_move, last_player):
            return self._mate(last_player, ply)
        if not self._remaining:
            return 0
        # 在深度截断前检查精确战术；获胜点不受普通候选截断限制。
        wins = self._winning_points(player)
        if wins:
            return self._mate(player, ply + 1)
        threats = self._winning_points(3 - player)
        if len(threats) >= 2:
            return self._mate(3 - player, ply + 2)
        if not threats and self._forks[player]:
            # 双获胜点完整枚举；对手当前无一步胜点，无法一步全部封堵。
            return self._mate(player, ply + 3)
        if depth <= 0 and extension <= 0:
            return self._evaluate()

        depth = max(0, depth)
        cached, alpha, beta, preferred = self._probe(player, depth, extension, alpha, beta)
        if cached is not None:
            return cached
        # 记录缓存收紧后的有效窗口，避免将窄窗口剪枝结果误标为 EXACT。
        original_alpha, original_beta = alpha, beta
        maximizing = player == self.player_id
        stand_pat = None
        if threats:
            moves = threats
        elif depth == 0:
            # 静态截断后只探索会制造一步威胁的着法，禁止无限延伸。
            forcing = self._forcing[player]
            if not forcing:
                return self._evaluate()
            stand_pat = self._evaluate()
            if maximizing:
                alpha = max(alpha, stand_pat)
            else:
                beta = min(beta, stand_pat)
            if alpha >= beta:
                return stand_pat
            moves = sorted(forcing, key=lambda p: (
                -self._move_gains(p, player)[0], self._distances[p], p))[:QUIET_FORCE_LIMIT]
            self.stats["forcing_nodes"] += 1
        else:
            moves = self._rank(player, self._candidates())
        moves = self._prefer(moves, preferred)
        next_extension = extension
        if depth == 0:
            next_extension -= 1
            self.stats["extensions"] += 1
        best = (stand_pat if stand_pat is not None else
                -2 * self.win_score if maximizing else 2 * self.win_score)
        best_move = None
        for p in moves:
            self._check_time()
            self._place(p, player)
            try:
                score = self._search(3 - player, max(0, depth - 1), alpha, beta,
                                     p, player, ply + 1, next_extension)
            finally:
                self._undo(p)
            if (maximizing and score > best) or (not maximizing and score < best):
                best, best_move = score, p
            if maximizing:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if alpha >= beta:
                self.stats["cutoffs"] += 1
                break
        self._check_time()  # 中断节点不写入置换表。
        flag = (UPPERBOUND if best <= original_alpha else
                LOWERBOUND if best >= original_beta else EXACT)
        self._store(player, depth, extension, best, flag, best_move)
        return best
