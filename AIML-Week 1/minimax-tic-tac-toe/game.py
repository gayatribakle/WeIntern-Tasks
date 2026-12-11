"""Tic-Tac-Toe board logic and CLI display helpers."""

WINNING_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # Rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # Columns
    (0, 4, 8), (2, 4, 6),             # Diagonals
)


def create_board():
    """Return an empty 3x3 board represented as a 9-element list."""
    return [" "] * 9


def available_moves(board):
    """Return indices (0-8) of empty cells."""
    return [i for i, cell in enumerate(board) if cell == " "]


def check_winner(board):
    """Return 'X' or 'O' if there is a winner, otherwise None."""
    for a, b, c in WINNING_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_board_full(board):
    """Return True if no empty cells remain."""
    return " " not in board


def format_board(board):
    """Return a clean CLI representation of the 3x3 board with position hints."""
    cells = [cell if cell != " " else str(idx + 1) for idx, cell in enumerate(board)]
    rows = [
        f" {cells[0]} | {cells[1]} | {cells[2]} ",
        "---+---+---",
        f" {cells[3]} | {cells[4]} | {cells[5]} ",
        "---+---+---",
        f" {cells[6]} | {cells[7]} | {cells[8]} ",
    ]
    return "\n".join(rows)
