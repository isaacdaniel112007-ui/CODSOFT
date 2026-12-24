# AI Tic-Tac-Toe (Minimax + Alpha-Beta Pruning)

An unbeatable, modern dark-themed **AI Tic-Tac-Toe** desktop game built in Python with **Tkinter**. The AI opponent uses the **Minimax** decision algorithm optimized with **Alpha-Beta Pruning** to evaluate game states deterministically and play optimally on every turn—making it impossible for a human player to defeat.

---

## Objectives

- Build a complete, responsive, and visually polished Tic-Tac-Toe desktop application in Python without any external AI APIs or random move fallbacks.
- Implement a clean separation between core game rules (`game.py`), adversarial search AI (`ai.py`), and the graphical user interface (`main.py`).
- Guarantee optimal, unbeatable AI decision-making using **Minimax** with **Alpha-Beta Pruning** and depth-aware scoring.
- Provide clear turn indicators, live AI search telemetry, winning-line highlights, scoreboard tracking, and round/session reset controls.

---

## Technologies Used

- **Language:** Python 3.9+ (tested on Python 3.15.3)
- **GUI Framework:** Tkinter (`tkinter`, Tk 9.0)
- **AI Algorithm:** Minimax with Alpha-Beta Pruning (pure Python, zero external dependencies)
- **Testing:** Python `unittest` (rule validation, Alpha-Beta pruning verification, exhaustive game-tree unbeatability proof, and GUI integration tests)

---

## How the AI Works

### Minimax Algorithm

Tic-Tac-Toe is a two-player, zero-sum, deterministic game with perfect information. **Minimax** explores future turns recursively by assuming both players act optimally:

- **Maximizing Player (`O` — AI):** Selects the move that **maximizes** the guaranteed minimum outcome.
- **Minimizing Player (`X` — Human):** Assumed to select the move that **minimizes** the AI's score.

#### Depth-Aware Terminal Scoring

Terminal board states are scored relative to search depth (`depth` = number of plies from the AI's candidate move):

| Terminal Outcome | Score Formula | Intuition |
|---|---|---|
| **AI Wins (`O`)** | `10 - depth` | Prefer faster victories over slower ones |
| **Human Wins (`X`)** | `depth - 10` | Delay any forced loss as long as possible |
| **Draw** | `0` | Neutral outcome when neither side can force a win |

Because every legal continuation from a given board is accounted for, the AI never misses an immediate win, never overlooks a blocking move, and never falls into a fork trap.

### Alpha-Beta Pruning

Plain Minimax inspects every node in the remaining game tree, even when a branch is already proven to be worse than an option discovered earlier. **Alpha-Beta Pruning** eliminates redundant branches without ever altering the final optimal score or chosen move:

- **`alpha`**: Best (highest) score the maximizing player (`AI`) is already guaranteed along the current path (initialized to `-∞`).
- **`beta`**: Best (lowest) score the minimizing player (`Human`) is already guaranteed along the current path (initialized to `+∞`).
- **Cutoff Condition (`beta <= alpha`)**:
  - When minimizing, if `beta <= alpha`, the maximizing ancestor already has a strictly better alternative, so the remaining moves in this branch are pruned.
  - When maximizing, if `beta <= alpha`, the minimizing ancestor will never allow play to reach this node, so the remaining moves are pruned.

To maximize pruning efficiency deterministically, candidate cells are inspected in strategic priority order: **center (`4`) → corners (`0, 2, 6, 8`) → edges (`1, 3, 5, 7`)**.

---

## Project Structure

```text
AI-Tic-Tac-Toe/
│
├── main.py              # Application entry point and dark-themed Tkinter GUI
├── game.py              # 3x3 board state, move validation, win/draw detection
├── ai.py                # Minimax algorithm with Alpha-Beta Pruning & search stats
├── requirements.txt     # Runtime environment notes (Python standard library only)
├── README.md            # Project documentation
├── assets/              # App icon and GUI gameplay screenshots
│   ├── icon.png
│   ├── gameplay_midgame.png
│   └── gameplay_ai_win.png
└── tests/
    └── test_tictactoe.py # Unit, exhaustive AI unbeatability, and GUI tests
```

---

## Installation Instructions

1. **Ensure Python 3.9+ is installed** with Tkinter support:
   ```bash
   python --version
   ```
   *(On Windows and macOS, Tkinter is included with the standard Python installer. On Debian/Ubuntu Linux, install it with `sudo apt-get install python3-tk` if missing.)*

2. **Navigate to the project directory**:
   ```bash
   cd AI-Tic-Tac-Toe
   ```

3. *(Optional)* Inspect `requirements.txt`—no third-party `pip` packages are required:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project

Launch the Tkinter GUI application:

```bash
python main.py
```

*(If your system uses a versioned binary such as `python3` or `python3.15`, run `python3 main.py` or `python3.15 main.py`.)*

### Running the Test Suite

Run all unit, exhaustive AI unbeatability, and GUI integration tests:

```bash
python -m unittest discover -s tests -v
```

---

## Screenshots

| Mid-Game Evaluation & Live AI Telemetry | AI Victory & Winning-Line Highlight |
|---|---|
| ![Mid-Game Gameplay](assets/gameplay_midgame.png) | ![AI Win Highlight](assets/gameplay_ai_win.png) |

---

## Example Gameplay

1. Launch the application (`python main.py`). You play as **`X`** (blue) and move first.
2. Click any empty cell on the 3×3 board to place **`X`**.
3. The status banner briefly switches to **AI Turn (O) — Thinking...** while `MinimaxAI` computes the optimal response using Alpha-Beta Pruning, then places **`O`** (purple) automatically and displays the number of states evaluated, branches pruned, and search time in milliseconds.
4. Continue alternating turns until either:
   - **AI Wins:** The winning 3-in-a-row cells highlight in purple and the **AI (O)** scoreboard increments.
   - **Draw:** All 9 squares fill with no winner, and the **DRAWS** scoreboard increments.
   - **Human Wins:** Detected immediately for completeness (note: optimal Minimax guarantees `0` losses for the AI).
5. Use **Restart Game** to clear the board for another round while keeping your scoreboard, or **New Game** to reset both the board and all scores to zero.
