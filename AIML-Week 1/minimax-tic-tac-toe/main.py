"""CLI Tic-Tac-Toe game against an optimal Minimax opponent with win/loss tracking."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from game import available_moves, check_winner, create_board, format_board, is_board_full
from minimax import find_best_move


class ScoreTracker:
    """Tracks player wins, losses, and draws across rounds."""

    def __init__(self):
        self.wins = 0
        self.losses = 0
        self.draws = 0

    def record(self, winner, human_mark, ai_mark):
        if winner == human_mark:
            self.wins += 1
        elif winner == ai_mark:
            self.losses += 1
        else:
            self.draws += 1

    def summary(self):
        return f"Scoreboard -> Wins: {self.wins} | Losses: {self.losses} | Draws: {self.draws}"


def choose_marks():
    """Let the player choose X (first) or O (second)."""
    while True:
        choice = input("Choose your mark — X (goes first) or O (goes second) [X]: ").strip().upper()
        if choice in ("", "X"):
            return "X", "O"
        if choice == "O":
            return "O", "X"
        print("Invalid choice. Please enter X or O.")


def get_human_move(board):
    """Prompt the human player for a valid move (1-9) or 'q' to quit."""
    valid = set(available_moves(board))
    while True:
        raw = input("Your move (1-9, or 'q' to quit): ").strip().lower()
        if raw in ("q", "quit", "exit"):
            return None
        if raw.isdigit():
            pos = int(raw) - 1
            if pos in valid:
                return pos
        print("Invalid move. Pick an empty cell number from 1 to 9.")


def play_round(scores):
    """Play a single round of Tic-Tac-Toe and update the scoreboard."""
    human_mark, ai_mark = choose_marks()
    board = create_board()
    current_turn = "X"

    print("\nBoard positions are numbered 1-9:")
    print(format_board(board))

    while True:
        if current_turn == human_mark:
            move = get_human_move(board)
            if move is None:
                return False
            board[move] = human_mark
        else:
            print("\nAI is thinking...")
            move = find_best_move(board, ai_mark=ai_mark, human_mark=human_mark)
            board[move] = ai_mark
            print(f"AI ({ai_mark}) played cell {move + 1}.")

        print("\n" + format_board(board))

        winner = check_winner(board)
        if winner or is_board_full(board):
            scores.record(winner, human_mark, ai_mark)
            if winner == human_mark:
                print("\nResult: You win!")
            elif winner == ai_mark:
                print("\nResult: AI wins!")
            else:
                print("\nResult: It's a draw!")
            print(scores.summary())
            return True

        current_turn = "O" if current_turn == "X" else "X"


def main():
    print("=== Tic-Tac-Toe vs Minimax AI ===")
    scores = ScoreTracker()

    try:
        while True:
            completed = play_round(scores)
            if not completed:
                break
            again = input("\nPlay another round? (y/n) [y]: ").strip().lower()
            if again in ("n", "no"):
                break
            print()
    except (EOFError, KeyboardInterrupt):
        print()

    print(f"\nFinal {scores.summary()}")
    print("Thanks for playing!")


if __name__ == "__main__":
    main()
