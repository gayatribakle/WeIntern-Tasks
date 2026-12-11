"""Minimax algorithm for optimal Tic-Tac-Toe decision-making."""

from game import available_moves, check_winner, is_board_full


def minimax(board, depth, is_maximizing, ai_mark, human_mark):
    """Recursively evaluate board states using the Minimax algorithm.

    Prefers faster wins (+10 - depth) and slower losses (-10 + depth).
    """
    winner = check_winner(board)
    if winner == ai_mark:
        return 10 - depth
    if winner == human_mark:
        return depth - 10
    if is_board_full(board):
        return 0

    if is_maximizing:
        best_score = float("-inf")
        for move in available_moves(board):
            board[move] = ai_mark
            score = minimax(board, depth + 1, False, ai_mark, human_mark)
            board[move] = " "
            if score > best_score:
                best_score = score
        return best_score

    best_score = float("inf")
    for move in available_moves(board):
        board[move] = human_mark
        score = minimax(board, depth + 1, True, ai_mark, human_mark)
        board[move] = " "
        if score < best_score:
            best_score = score
    return best_score


def find_best_move(board, ai_mark="O", human_mark="X"):
    """Return the optimal cell index (0-8) for the AI player."""
    best_score = float("-inf")
    best_move = None

    for move in available_moves(board):
        board[move] = ai_mark
        score = minimax(board, 0, False, ai_mark, human_mark)
        board[move] = " "
        if score > best_score:
            best_score = score
            best_move = move

    return best_move
