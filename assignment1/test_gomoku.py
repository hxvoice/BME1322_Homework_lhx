# -*- coding: utf-8 -*-
"""test_gomoku.py — BME1322 Assignment 1：GomokuGame 规则与状态验证。"""

import importlib.util
import pathlib
import time
import unittest

from gomoku_game import BLACK, EMPTY, WHITE, GomokuGame

# 5x5 满盘和棋布局：黑 13 子、白 12 子，恰好由黑先填满，任一方都不成五连。
FULL_BOARD_DRAW_LAYOUT = (
    (1, 1, 2, 2, 1),
    (2, 2, 1, 1, 2),
    (1, 1, 2, 2, 1),
    (2, 2, 1, 1, 2),
    (1, 1, 2, 2, 1),
)


def snapshot(game):
    """返回棋局完整状态，用于确认非法操作不改变任何状态。"""
    return ([row[:] for row in game.board], game.current_player,
            game.move_count, game.winner, game.finished)


def interleave(black_moves, white_moves):
    """把黑白着法合并为实际落子顺序（黑先，逐个交替）。"""
    moves = []
    for index, move in enumerate(black_moves):
        moves.append(move)
        if index < len(white_moves):
            moves.append(white_moves[index])
    return moves


def play_moves(game, moves):
    """按给定顺序逐个落子。"""
    for row, col in moves:
        game.play_move(row, col)


def play_layout(game, layout):
    """按目标布局落子：每步取当前方在布局中下一个尚未填入的格子。"""
    pending = {BLACK: [], WHITE: []}
    for row, values in enumerate(layout):
        for col, value in enumerate(values):
            pending[value].append((row, col))
    while game.move_count < game.board_size * game.board_size:
        row, col = pending[game.current_player].pop(0)
        game.play_move(row, col)


class TestInitialState(unittest.TestCase):
    """构造参数与初始状态。"""

    def test_default_state(self):
        game = GomokuGame()
        self.assertEqual(game.board_size, 15)
        self.assertEqual(game.win_length, 5)
        self.assertEqual(game.board, [[EMPTY] * 15 for _ in range(15)])
        self.assertEqual(game.current_player, BLACK)
        self.assertEqual(game.move_count, 0)
        self.assertIsNone(game.winner)
        self.assertFalse(game.finished)

    def test_configurable_sizes(self):
        for board_size, win_length in ((5, 5), (5, 3), (9, 4), (15, 5)):
            with self.subTest(board_size=board_size, win_length=win_length):
                game = GomokuGame(board_size, win_length)
                self.assertEqual((game.board_size, game.win_length),
                                 (board_size, win_length))
                self.assertEqual(len(game.board), board_size)
                self.assertTrue(all(len(row) == board_size for row in game.board))
                self.assertTrue(all(cell == EMPTY
                                    for row in game.board for cell in row))

    def test_rows_and_instances_are_isolated(self):
        first = GomokuGame(5, 5)
        second = GomokuGame(5, 5)
        self.assertIsNot(first.board, second.board)
        self.assertIsNot(first.board[0], first.board[1])
        for row in first.board:
            self.assertIsNot(row, second.board[0])
        first.play_move(2, 2)
        self.assertEqual(second.board[2][2], EMPTY)
        self.assertEqual(second.move_count, 0)
        self.assertEqual(second.current_player, BLACK)
        self.assertIsNone(second.winner)
        self.assertFalse(second.finished)

    def test_invalid_board_size(self):
        for board_size in (4, 16, 0, -1, 3, 15.0, "15", None, True, False):
            with self.subTest(board_size=board_size):
                with self.assertRaises(ValueError):
                    GomokuGame(board_size, 3)

    def test_invalid_win_length(self):
        for win_length in (2, 0, -5, 6, 5.0, "5", None, True):
            with self.subTest(win_length=win_length):
                with self.assertRaises(ValueError):
                    GomokuGame(5, win_length)


class TestPlayMove(unittest.TestCase):
    """合法落子、轮次交替与非法落子。"""

    def test_black_plays_first_and_turns_alternate(self):
        game = GomokuGame()
        self.assertEqual(game.current_player, BLACK)
        self.assertIsNone(game.play_move(7, 7))
        self.assertEqual(game.board[7][7], BLACK)
        self.assertEqual(game.move_count, 1)
        self.assertEqual(game.current_player, WHITE)
        game.play_move(7, 8)
        self.assertEqual(game.board[7][8], WHITE)
        self.assertEqual(game.move_count, 2)
        self.assertEqual(game.current_player, BLACK)
        self.assertIsNone(game.winner)
        self.assertFalse(game.finished)

    def test_illegal_moves_keep_state_unchanged(self):
        game = GomokuGame()
        play_moves(game, interleave([(7, 7)], [(0, 0)]))
        before = snapshot(game)
        illegal = ((15, 0), (-1, 0), (0, 15), (0, -1), (7, 7), (0, 0),
                   (7.0, 1), (1, 2.0), (True, 3), (4, False), ("1", 2),
                   (None, 1), ("x", 0))
        for row, col in illegal:
            with self.subTest(row=row, col=col):
                with self.assertRaises(ValueError):
                    game.play_move(row, col)
                self.assertEqual(snapshot(game), before)
        self.assertEqual(game.move_count, 2)
        self.assertEqual(game.board[7][7], BLACK)
        self.assertEqual(game.board[0][0], WHITE)

    def test_cannot_play_after_win(self):
        game = GomokuGame(7, 3)
        play_moves(game, interleave([(3, 1), (3, 2), (3, 3)], [(0, 0), (0, 2)]))
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.current_player, BLACK)
        before = snapshot(game)
        for row, col in ((6, 6), (0, 1), (3, 3), (7, 0), (0, 0), ("x", 0)):
            with self.subTest(row=row, col=col):
                with self.assertRaises(ValueError):
                    game.play_move(row, col)
                self.assertEqual(snapshot(game), before)


class TestWinConditions(unittest.TestCase):
    """横、竖、两条斜线的胜负判定与不误判。"""

    def assert_black_wins(self, game, black_moves, white_moves):
        play_moves(game, interleave(black_moves, white_moves))
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.current_player, BLACK)
        self.assertEqual(game.move_count, len(black_moves) + len(white_moves))

    def test_horizontal_win(self):
        game = GomokuGame()
        self.assert_black_wins(game, [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)],
                               [(0, 0), (0, 2), (0, 4), (0, 6)])

    def test_vertical_win(self):
        game = GomokuGame()
        self.assert_black_wins(game, [(3, 7), (4, 7), (5, 7), (6, 7), (7, 7)],
                               [(0, 0), (0, 2), (0, 4), (0, 6)])

    def test_diagonal_wins(self):
        game = GomokuGame()
        self.assert_black_wins(game, [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)],
                               [(0, 0), (0, 2), (0, 4), (0, 6)])
        game = GomokuGame()
        self.assert_black_wins(game, [(7, 3), (6, 4), (5, 5), (4, 6), (3, 7)],
                               [(0, 0), (0, 2), (0, 4), (0, 6)])

    def test_wins_on_board_edges(self):
        game = GomokuGame()
        self.assert_black_wins(game, [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
                               [(14, 0), (14, 2), (14, 4), (14, 6)])
        game = GomokuGame()
        self.assert_black_wins(game,
                               [(10, 14), (11, 14), (12, 14), (13, 14), (14, 14)],
                               [(0, 0), (0, 2), (0, 4), (0, 6)])

    def test_white_wins(self):
        game = GomokuGame()
        play_moves(game, interleave([(0, 0), (0, 2), (0, 4), (0, 6), (0, 8)],
                                    [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)]))
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, WHITE)
        self.assertEqual(game.current_player, WHITE)
        self.assertEqual(game.move_count, 10)

    def test_several_board_and_win_settings(self):
        cases = (
            (7, 3, [(3, 1), (3, 2), (3, 3)], [(0, 0), (0, 2)]),
            (5, 4, [(2, 0), (2, 1), (2, 2), (2, 3)], [(0, 0), (0, 2), (4, 4)]),
            (9, 3, [(8, 6), (8, 7), (8, 8)], [(0, 0), (0, 1)]),
        )
        for board_size, win_length, black_moves, white_moves in cases:
            with self.subTest(board_size=board_size, win_length=win_length):
                game = GomokuGame(board_size, win_length)
                self.assert_black_wins(game, black_moves, white_moves)

    def test_no_false_win_when_line_is_short(self):
        game = GomokuGame()
        play_moves(game, interleave([(7, 3), (7, 4), (7, 5), (7, 6)],
                                    [(0, 0), (0, 2), (0, 4), (0, 6)]))
        self.assertFalse(game.finished)
        self.assertIsNone(game.winner)

    def test_no_false_win_across_empty_cells(self):
        game = GomokuGame()
        play_moves(game, interleave([(7, 2), (7, 3), (7, 4), (7, 6), (7, 7), (7, 8)],
                                    [(0, 0), (0, 2), (0, 4), (0, 6), (0, 8)]))
        self.assertFalse(game.finished)
        self.assertIsNone(game.winner)

    def test_no_false_win_when_blocked_by_opponent(self):
        game = GomokuGame()
        play_moves(game, interleave([(7, 2), (7, 3), (7, 4), (7, 5), (10, 10)],
                                    [(7, 6), (0, 0), (0, 2), (0, 4)]))
        self.assertFalse(game.finished)
        self.assertIsNone(game.winner)
        self.assertEqual(game.board[7][6], WHITE)

    def test_long_line_wins(self):
        game = GomokuGame()
        play_moves(game, interleave(
            [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7), (7, 8), (7, 5)],
            [(0, 0), (0, 2), (0, 4), (0, 6), (0, 8), (0, 10)]))
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.move_count, 13)
        self.assertEqual([game.board[7][col] for col in range(2, 9)], [BLACK] * 7)


class TestEndingAndDraw(unittest.TestCase):
    """满盘和棋、最后一手成连与终局锁定。"""

    def test_full_board_is_draw(self):
        game = GomokuGame(5, 5)
        play_layout(game, FULL_BOARD_DRAW_LAYOUT)
        self.assertEqual(game.move_count, 25)
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, 0)
        self.assertEqual(game.board, [list(row) for row in FULL_BOARD_DRAW_LAYOUT])

    def test_last_move_completes_line_wins_not_draw(self):
        game = GomokuGame(5, 5)
        black_moves = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3),
                       (2, 4), (3, 1), (3, 2), (3, 3), (4, 4), (0, 0)]
        white_moves = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (2, 0), (3, 0),
                       (4, 0), (3, 4), (4, 1), (4, 2), (4, 3)]
        play_moves(game, interleave(black_moves, white_moves))
        self.assertEqual(game.move_count, 25)
        self.assertTrue(game.finished)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(game.current_player, BLACK)
        self.assertEqual([game.board[index][index] for index in range(5)],
                         [BLACK] * 5)

    def test_cannot_play_after_draw(self):
        game = GomokuGame(5, 5)
        play_layout(game, FULL_BOARD_DRAW_LAYOUT)
        before = snapshot(game)
        with self.assertRaises(ValueError):
            game.play_move(2, 2)
        self.assertEqual(snapshot(game), before)

    def test_cannot_play_after_last_move_win(self):
        game = GomokuGame(7, 3)
        play_moves(game, interleave([(0, 0), (0, 1), (0, 2)], [(6, 6), (6, 5)]))
        self.assertTrue(game.finished)
        before = snapshot(game)
        with self.assertRaises(ValueError):
            game.play_move(3, 3)
        self.assertEqual(snapshot(game), before)


# ======================================================================
# Phase 3：AI 协议与搜索测试（一律通过公开 get_move 检查）
# ======================================================================

AI_MODULE_PATH = pathlib.Path(__file__).resolve().with_name('gomoku_ai.py')


def load_ai_module():
    """按文件路径独立加载 gomoku_ai.py。"""
    spec = importlib.util.spec_from_file_location('gomoku_ai_under_test', AI_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AI_MODULE = load_ai_module()
GomokuAI = AI_MODULE.GomokuAI


def make_board(board_size, stones=()):
    """按 (row, col, player) 列表构造全 0 棋盘。"""
    board = [[EMPTY] * board_size for _ in range(board_size)]
    for row, col, player in stones:
        board[row][col] = player
    return board


def sample_stones(board_size):
    """返回一小块固定非空布局（4 子，N >= 3 均合法）。"""
    stones = ((0, 0, BLACK), (0, 1, WHITE), (1, 0, WHITE), (1, 1, BLACK))
    return [stone for stone in stones if stone[0] < board_size and stone[1] < board_size]


class AITestCase(unittest.TestCase):
    """AI 测试共用的断言。"""

    def assert_legal_move(self, board, move):
        self.assertIsInstance(move, tuple)
        self.assertEqual(len(move), 2)
        for value in move:
            self.assertIsInstance(value, int)
            self.assertNotIsInstance(value, bool)
        row, col = move
        self.assertTrue(0 <= row < len(board), f"行越界：{move}")
        self.assertTrue(0 <= col < len(board), f"列越界：{move}")
        self.assertEqual(board[row][col], EMPTY, f"该位置已有棋子：{move}")


class TestAIProtocol(AITestCase):
    """AI 协议层：构造参数、棋盘与时限校验、基础返回。"""

    def test_name_constant(self):
        self.assertEqual(AI_MODULE.NAME, 'minimax')

    def test_constructor_rejects_invalid_arguments(self):
        for player_id in (0, 3, -1, True, False, '1', None, 1.0):
            with self.subTest(player_id=player_id):
                with self.assertRaises(ValueError):
                    GomokuAI(player_id, 9, 4)
        for board_size in (2, 1, 0, -3, True, 3.0, '3', None):
            with self.subTest(board_size=board_size):
                with self.assertRaises(ValueError):
                    GomokuAI(1, board_size, 3)
        for win_length in (2, 0, -1, 10, True, 3.0, '3', None):
            with self.subTest(win_length=win_length):
                with self.assertRaises(ValueError):
                    GomokuAI(1, 9, win_length)

    def test_constructor_accepts_various_settings(self):
        settings = ((1, 3, 3), (2, 3, 3), (1, 5, 3), (2, 9, 4), (1, 15, 5), (2, 9, 6))
        for player_id, board_size, win_length in settings:
            with self.subTest(board_size=board_size, win_length=win_length):
                ai = GomokuAI(player_id, board_size, win_length)
                self.assertEqual((ai.player_id, ai.board_size, ai.win_length),
                                 (player_id, board_size, win_length))
                self.assertEqual(ai.opponent, 3 - player_id)

    def test_invalid_board_raises(self):
        ai = GomokuAI(1, 5, 3)
        wrong_shape = (
            [[EMPTY] * 5 for _ in range(4)],
            [[EMPTY] * 4 for _ in range(5)],
            [EMPTY] * 5,
        )
        for board in wrong_shape:
            with self.subTest(board=board):
                with self.assertRaises(ValueError):
                    ai.get_move(board, None, 0.5)
        for cell in (True, False, 3, -1, 'x', 1.0, None):
            board = make_board(5)
            board[2][2] = cell
            with self.subTest(cell=cell):
                with self.assertRaises(ValueError):
                    ai.get_move(board, None, 0.5)

    def test_full_board_raises(self):
        ai = GomokuAI(1, 3, 3)
        board = [[1, 2, 1], [2, 1, 2], [1, 2, 1]]
        with self.assertRaises(ValueError):
            ai.get_move(board, None, 0.5)


    def test_invalid_time_limit_raises(self):
        ai = GomokuAI(1, 5, 3)
        board = make_board(5)
        for time_limit in (0, -1, 0.0, True, False, '1', None,
                           float('inf'), float('-inf'), float('nan')):
            with self.subTest(time_limit=time_limit):
                with self.assertRaises(ValueError):
                    ai.get_move(board, None, time_limit)

    def test_empty_board_returns_center(self):
        for board_size, win_length in ((5, 3), (9, 4), (15, 5), (9, 6), (4, 3)):
            for player_id in (1, 2):
                with self.subTest(board_size=board_size, player_id=player_id):
                    ai = GomokuAI(player_id, board_size, win_length)
                    board = make_board(board_size)
                    center = (board_size // 2, board_size // 2)
                    self.assertEqual(ai.get_move(board, None, 0.2), center)
                    self.assertEqual(ai.get_move(board, (0, 0), 0.2), center)

    def test_moves_are_legal_and_board_is_never_modified(self):
        for board_size, win_length in ((5, 3), (9, 4), (15, 5), (9, 6)):
            for player_id in (1, 2):
                with self.subTest(board_size=board_size, player_id=player_id):
                    ai = GomokuAI(player_id, board_size, win_length)
                    board = make_board(board_size, sample_stones(board_size))
                    before = [row[:] for row in board]
                    for _ in range(2):
                        self.assert_legal_move(board, ai.get_move(board, None, 0.1))
                    self.assertEqual(board, before)

    def test_instances_are_independent(self):
        first = GomokuAI(1, 9, 4)
        second = GomokuAI(2, 9, 4)
        board = make_board(9, sample_stones(9))
        before = [row[:] for row in board]
        for _ in range(3):
            self.assert_legal_move(board, first.get_move(board, None, 0.1))
        self.assert_legal_move(board, second.get_move(board, None, 0.1))
        self.assertEqual(board, before)
        self.assertEqual(first.player_id, 1)
        self.assertEqual(second.player_id, 2)


class TestAITactics(AITestCase):
    """战术：立即获胜、单点防守、多威胁与 K=6 语义。"""

    def test_immediate_win_in_all_directions(self):
        cases = (
            ([(7, 3, 1), (7, 4, 1), (7, 5, 1), (7, 6, 1), (7, 2, 2)], (7, 7)),
            ([(3, 7, 1), (4, 7, 1), (5, 7, 1), (6, 7, 1), (2, 7, 2)], (7, 7)),
            ([(3, 3, 1), (4, 4, 1), (5, 5, 1), (6, 6, 1), (2, 2, 2)], (7, 7)),
            ([(7, 3, 1), (6, 4, 1), (5, 5, 1), (4, 6, 1), (8, 2, 2)], (3, 7)),
            ([(0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1)], (0, 4)),
            ([(10, 14, 1), (11, 14, 1), (12, 14, 1), (13, 14, 1), (9, 14, 2)], (14, 14)),
        )
        for stones, expected in cases:
            for player_id in (1, 2):
                with self.subTest(expected=expected, player_id=player_id):
                    ai = GomokuAI(player_id, 15, 5)
                    board = make_board(15, [(r, c, player_id if p == 1 else 3 - player_id)
                                            for r, c, p in stones])
                    self.assertEqual(ai.get_move(board, None, 0.3), expected)

    def test_blocks_single_opponent_win(self):
        cases = (
            ([(7, 3, 2), (7, 4, 2), (7, 5, 2), (7, 6, 2), (7, 2, 1)], (7, 7)),
            ([(3, 7, 2), (4, 7, 2), (5, 7, 2), (6, 7, 2), (2, 7, 1)], (7, 7)),
            ([(3, 3, 2), (4, 4, 2), (5, 5, 2), (6, 6, 2), (2, 2, 1)], (7, 7)),
            ([(7, 3, 2), (6, 4, 2), (5, 5, 2), (4, 6, 2), (8, 2, 1)], (3, 7)),
            ([(0, 0, 2), (0, 1, 2), (0, 2, 2), (0, 3, 2)], (0, 4)),
            ([(10, 14, 2), (11, 14, 2), (12, 14, 2), (13, 14, 2), (9, 14, 1)], (14, 14)),
        )
        for stones, expected in cases:
            for player_id in (1, 2):
                with self.subTest(expected=expected, player_id=player_id):
                    ai = GomokuAI(player_id, 15, 5)
                    board = make_board(15, [(r, c, player_id if p == 2 else 3 - player_id)
                                            for r, c, p in stones])
                    self.assertEqual(ai.get_move(board, (7, 7), 0.3), expected)


    def test_own_immediate_win_takes_priority(self):
        ai = GomokuAI(1, 15, 5)
        board = make_board(15, [
            (7, 3, 1), (7, 4, 1), (7, 5, 1), (7, 6, 1), (7, 2, 2),
            (10, 3, 2), (10, 4, 2), (10, 5, 2), (10, 6, 2), (10, 2, 1),
        ])
        self.assertEqual(ai.get_move(board, None, 0.3), (7, 7))

    def test_multiple_threats_returns_legal_move(self):
        ai = GomokuAI(1, 15, 5)
        board = make_board(15, [
            (7, 3, 2), (7, 4, 2), (7, 5, 2), (7, 6, 2),
            (3, 10, 2), (4, 10, 2), (5, 10, 2), (6, 10, 2),
        ])
        move = ai.get_move(board, None, 0.2)
        self.assert_legal_move(board, move)
        self.assertIn(move, {(7, 2), (7, 7), (2, 10), (7, 10)})

    def test_k6_requires_six_in_a_row(self):
        ai = GomokuAI(1, 9, 6)
        board = make_board(9, [(0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)])
        self.assertEqual(ai.get_move(board, None, 0.3), (0, 5))

    def test_k6_does_not_treat_five_as_win(self):
        ai = GomokuAI(1, 9, 6)
        board = make_board(9, [
            (0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1),
            (8, 0, 2), (8, 1, 2), (8, 2, 2), (8, 3, 2), (8, 4, 2),
        ])
        self.assertEqual(ai.get_move(board, None, 0.3), (8, 5))


class TestAITimeBudget(AITestCase):
    """时限：在非空 (9,4)、(15,5) 棋盘上实测 0.2 秒与 1.0 秒预算。"""

    def test_budget_respected_and_move_legal(self):
        for board_size, win_length in ((9, 4), (15, 5)):
            ai = GomokuAI(1, board_size, win_length)
            stones = []
            for index in range(6):
                stones.append((index, index, 1 if index % 2 == 0 else 2))
                stones.append((index, index + 1, 2 if index % 2 == 0 else 1))
            board = make_board(board_size, stones)
            before = [row[:] for row in board]
            for budget in (0.2, 1.0):
                with self.subTest(board_size=board_size, budget=budget):
                    start = time.perf_counter()
                    move = ai.get_move(board, (0, 1), budget)
                    elapsed = time.perf_counter() - start
                    self.assertLess(elapsed, budget)
                    self.assert_legal_move(board, move)
                    self.assertEqual(board, before)
                    print(f"\n[timing] N={board_size} K={win_length} "
                          f"budget={budget:.1f}s elapsed={elapsed:.3f}s move={move}")


if __name__ == "__main__":
    unittest.main()




