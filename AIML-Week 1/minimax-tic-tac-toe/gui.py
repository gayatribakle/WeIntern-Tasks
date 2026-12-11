"""Simple Tkinter GUI for Tic-Tac-Toe against the Minimax AI opponent."""

import os
import sys
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from game import WINNING_LINES, check_winner, create_board, is_board_full
from main import ScoreTracker
from minimax import find_best_move


class TicTacToeGUI:
    """Minimal Tkinter GUI reusing the core game and Minimax modules."""

    def __init__(self, root):
        self.root = root
        self.root.title("Tic-Tac-Toe vs Minimax AI")
        self.root.resizable(False, False)
        self.root.configure(padx=16, pady=16)

        self.scores = ScoreTracker()
        self.human_mark = "X"
        self.ai_mark = "O"
        self.board = create_board()
        self.game_over = False

        # Top scoreboard & status
        self.score_label = tk.Label(root, text=self._score_text(), font=("Segoe UI", 11, "bold"))
        self.score_label.pack(pady=(0, 6))

        self.status_label = tk.Label(root, text="Your turn (X)", font=("Segoe UI", 12))
        self.status_label.pack(pady=(0, 10))

        # 3x3 board buttons
        board_frame = tk.Frame(root)
        board_frame.pack()

        self.buttons = []
        for idx in range(9):
            btn = tk.Button(
                board_frame,
                text=" ",
                font=("Segoe UI", 22, "bold"),
                width=4,
                height=2,
                command=lambda i=idx: self.on_cell_click(i),
            )
            btn.grid(row=idx // 3, column=idx % 3, padx=3, pady=3)
            self.buttons.append(btn)

        self.default_btn_bg = self.buttons[0].cget("bg")

        # Mark selector (X goes first, O goes second)
        self.mark_var = tk.StringVar(value="X")
        options_frame = tk.Frame(root)
        options_frame.pack(pady=(12, 6))

        tk.Label(options_frame, text="Play as:", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 6))
        tk.Radiobutton(
            options_frame, text="X (First)", variable=self.mark_var, value="X",
            font=("Segoe UI", 10), command=self.new_round,
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            options_frame, text="O (Second)", variable=self.mark_var, value="O",
            font=("Segoe UI", 10), command=self.new_round,
        ).pack(side=tk.LEFT, padx=4)

        # Action buttons
        controls_frame = tk.Frame(root)
        controls_frame.pack(pady=(6, 0))

        tk.Button(controls_frame, text="New Round", font=("Segoe UI", 10), command=self.new_round).pack(
            side=tk.LEFT, padx=5
        )
        tk.Button(controls_frame, text="Reset Score", font=("Segoe UI", 10), command=self.reset_scores).pack(
            side=tk.LEFT, padx=5
        )

    def _score_text(self):
        return f"Wins: {self.scores.wins}   |   Losses: {self.scores.losses}   |   Draws: {self.scores.draws}"

    def new_round(self):
        """Reset board for a new round and let AI move first if human chose O."""
        self.human_mark = self.mark_var.get()
        self.ai_mark = "O" if self.human_mark == "X" else "X"
        self.board = create_board()
        self.game_over = False

        for btn in self.buttons:
            btn.config(text=" ", state=tk.NORMAL, bg=self.default_btn_bg, fg="black")

        if self.human_mark == "O":
            self.status_label.config(text="AI is thinking...")
            self.root.after(100, self._play_ai_turn)
        else:
            self.status_label.config(text=f"Your turn ({self.human_mark})")

    def reset_scores(self):
        """Reset wins/losses/draws and start a fresh round."""
        self.scores = ScoreTracker()
        self.score_label.config(text=self._score_text())
        self.new_round()

    def on_cell_click(self, idx):
        """Handle human click on cell idx, then trigger AI move."""
        if self.game_over or self.board[idx] != " ":
            return

        self._place_mark(idx, self.human_mark)
        if self._check_end_of_round():
            return

        self.status_label.config(text="AI is thinking...")
        self.root.update_idletasks()
        self._play_ai_turn()

    def _play_ai_turn(self):
        """Compute and place the optimal Minimax move for the AI."""
        if self.game_over:
            return
        move = find_best_move(self.board, ai_mark=self.ai_mark, human_mark=self.human_mark)
        if move is not None:
            self._place_mark(move, self.ai_mark)
        if not self._check_end_of_round():
            self.status_label.config(text=f"Your turn ({self.human_mark})")

    def _place_mark(self, idx, mark):
        self.board[idx] = mark
        color = "#1f6feb" if mark == "X" else "#d1242f"
        self.buttons[idx].config(text=mark, fg=color, disabledforeground=color, state=tk.DISABLED)

    def _highlight_winner(self, winner):
        win_bg = "#c8f7c5" if winner == self.human_mark else "#ffd6d6"
        for a, b, c in WINNING_LINES:
            if self.board[a] == self.board[b] == self.board[c] == winner:
                for idx in (a, b, c):
                    self.buttons[idx].config(bg=win_bg)
                break

    def _check_end_of_round(self):
        winner = check_winner(self.board)
        if winner or is_board_full(self.board):
            self.game_over = True
            for btn in self.buttons:
                btn.config(state=tk.DISABLED)

            self.scores.record(winner, self.human_mark, self.ai_mark)
            self.score_label.config(text=self._score_text())

            if winner == self.human_mark:
                self._highlight_winner(winner)
                self.status_label.config(text="You win!")
            elif winner == self.ai_mark:
                self._highlight_winner(winner)
                self.status_label.config(text="AI wins!")
            else:
                self.status_label.config(text="It's a draw!")
            return True
        return False


def main():
    root = tk.Tk()
    TicTacToeGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
