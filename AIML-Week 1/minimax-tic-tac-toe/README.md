# Minimax Game Opponent (Tic-Tac-Toe)

A minimal CLI Tic-Tac-Toe game where you play against an optimal AI opponent powered by the **Minimax algorithm** in pure Python.

## Features

- **Optimal Decision-Making** (`minimax.py`): Recursive Minimax search with depth scoring (`+10 - depth` for AI wins, `depth - 10` for losses, `0` for draws) so the AI never loses and picks the fastest win.
- **CLI & GUI Interfaces** (`game.py`, `main.py`, `gui.py`):
  - **CLI** (`main.py`): Clean 3x3 board display with `1–9` position numbers, choice to play as `X` (first) or `O` (second), and replay prompts.
  - **GUI** (`gui.py`): Minimal Tkinter window with clickable 3x3 grid, `X`/`O` selection, highlighted winning line, and live scoreboard.
- **Win/Loss Tracking** (`main.py`, `gui.py`): Tracks player **Wins**, **Losses**, and **Draws** across rounds in the session scoreboard.

## Project Structure

```text
minimax-tic-tac-toe/
├── game.py           # Board state, win/draw checks, and CLI rendering
├── minimax.py        # Recursive Minimax search and best-move selection
├── main.py           # CLI game loop and ScoreTracker
├── gui.py            # Tkinter GUI version
├── test_minimax.py   # Unit tests verifying optimal AI play and scoreboard
└── README.md
```

## Run & Test

```bash
python gui.py          # GUI version (Tkinter)
python main.py         # CLI version
python -m unittest test_minimax.py
```
