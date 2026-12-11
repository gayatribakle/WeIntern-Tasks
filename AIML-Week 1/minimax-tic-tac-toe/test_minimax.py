"""Unit tests for Minimax optimal decision-making and score tracking."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from game import available_moves, check_winner, create_board, is_board_full
from main import ScoreTracker
from minimax import find_best_move


class TestMinimaxOpponent(unittest.TestCase):
    def test_takes_immediate_win(self):
        # AI ('O') has two in a row at 0, 1 and should take 2 to win immediately
        board = [
            "O", "O", " ",
            "X", "X", " ",
            " ", " ", " ",
        ]
        self.assertEqual(find_best_move(board, ai_mark="O", human_mark="X"), 2)

    def test_blocks_immediate_loss(self):
        # Human ('X') threatens to win at cell 6; AI ('O') must block it
        board = [
            "X", " ", "O",
            "X", " ", " ",
            " ", " ", " ",
        ]
        self.assertEqual(find_best_move(board, ai_mark="O", human_mark="X"), 6)

    def test_ai_never_loses_against_all_human_lines(self):
        """Exhaustively verify AI ('O') never loses regardless of human ('X') moves."""
        def assert_no_ai_loss(board, turn):
            winner = check_winner(board)
            if winner is not None or is_board_full(board):
                self.assertNotEqual(winner, "X", msg=f"AI lost on board: {board}")
                return

            if turn == "O":
                move = find_best_move(board, ai_mark="O", human_mark="X")
                board[move] = "O"
                assert_no_ai_loss(board, "X")
                board[move] = " "
            else:
                for move in available_moves(board):
                    board[move] = "X"
                    assert_no_ai_loss(board, "O")
                    board[move] = " "

        # Start from human's first move (symmetry reduces wait time while testing all unique openings:
        # corner=0, edge=1, center=4)
        for opening in (0, 1, 4):
            board = create_board()
            board[opening] = "X"
            assert_no_ai_loss(board, "O")

    def test_score_tracker(self):
        scores = ScoreTracker()
        scores.record("X", human_mark="X", ai_mark="O")  # win
        scores.record("O", human_mark="X", ai_mark="O")  # loss
        scores.record(None, human_mark="X", ai_mark="O")  # draw
        self.assertEqual((scores.wins, scores.losses, scores.draws), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
