# -*- coding: utf-8 -*-
"""test_gomoku.py — BME1322 Assignment 1：GomokuGame 规则与状态验证。"""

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


if __name__ == "__main__":
    unittest.main()



