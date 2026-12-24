"""Core game logic, board state management, and win/draw detection for Tic-Tac-Toe."""

from __future__ import annotations

from typing import Optional

HUMAN = "X"
AI = "O"
EMPTY = ""

# All 8 winning 3-in-a-row index triplets: 3 horizontal, 3 vertical, 2 diagonal.
WINNING_COMBINATIONS: tuple[tuple[int, int, int], ...] = (
    # Horizontal rows
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    # Vertical columns
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    # Diagonals
    (0, 4, 8),
    (2, 4, 6),
)


def check_winner_on_board(
    board: list[str],
) -> tuple[Optional[str], Optional[tuple[int, int, int]]]:
    """Check whether a board has a winning 3-in-a-row line.

    Args:
        board: A 9-element list representing the 3x3 grid.

    Returns:
        A tuple of (winner_symbol, winning_line_indices), or (None, None)
        if no player has won yet.
    """
    for line in WINNING_COMBINATIONS:
        a, b, c = line
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a], line
    return None, None


class TicTacToeGame:
    """Manages the 3x3 Tic-Tac-Toe board, turn order, and game termination rules."""

    def __init__(self, starting_player: str = HUMAN) -> None:
        if starting_player not in (HUMAN, AI):
            raise ValueError(f"starting_player must be {HUMAN!r} or {AI!r}.")
        self.starting_player = starting_player
        self.board: list[str] = [EMPTY] * 9
        self.current_turn: str = starting_player
        self.winner: Optional[str] = None
        self.winning_line: Optional[tuple[int, int, int]] = None
        self.is_draw: bool = False
        self.game_over: bool = False
        self.move_history: list[tuple[int, str]] = []

    def reset(self, starting_player: Optional[str] = None) -> None:
        """Reset the board for a new round while keeping configuration intact."""
        if starting_player is not None:
            if starting_player not in (HUMAN, AI):
                raise ValueError(f"starting_player must be {HUMAN!r} or {AI!r}.")
            self.starting_player = starting_player

        self.board = [EMPTY] * 9
        self.current_turn = self.starting_player
        self.winner = None
        self.winning_line = None
        self.is_draw = False
        self.game_over = False
        self.move_history.clear()

    def is_valid_move(self, index: int) -> bool:
        """Return True if index points to an empty cell and the game is still active."""
        if self.game_over:
            return False
        if not isinstance(index, int) or not (0 <= index < 9):
            return False
        return self.board[index] == EMPTY

    def make_move(self, index: int, player: Optional[str] = None) -> bool:
        """Attempt to place a player's mark at the specified board index.

        Prevents moves on occupied cells, out-of-range indices, wrong turns,
        or after the game has already ended.

        Args:
            index: Board cell index from 0 to 8 (row-major).
            player: Optional player symbol ('X' or 'O'). Defaults to current_turn.

        Returns:
            True if the move was accepted and applied; False otherwise.
        """
        active_player = self.current_turn if player is None else player
        if active_player not in (HUMAN, AI):
            return False
        if active_player != self.current_turn:
            return False
        if not self.is_valid_move(index):
            return False

        self.board[index] = active_player
        self.move_history.append((index, active_player))
        self._evaluate_board_state()

        if not self.game_over:
            self.current_turn = AI if active_player == HUMAN else HUMAN

        return True

    def undo_move(self) -> Optional[tuple[int, str]]:
        """Revert the most recent move and restore active turn state."""
        if not self.move_history:
            return None

        index, player = self.move_history.pop()
        self.board[index] = EMPTY
        self.winner = None
        self.winning_line = None
        self.is_draw = False
        self.game_over = False
        self.current_turn = player
        return index, player

    def get_available_moves(self) -> list[int]:
        """Return a list of empty cell indices from 0 to 8."""
        return [idx for idx, cell in enumerate(self.board) if cell == EMPTY]

    def is_board_full(self) -> bool:
        """Return True if all 9 cells on the board are occupied."""
        return EMPTY not in self.board

    def check_winner(self) -> tuple[Optional[str], Optional[tuple[int, int, int]]]:
        """Return (winner, winning_line) for the current board."""
        return check_winner_on_board(self.board)

    def clone(self) -> TicTacToeGame:
        """Create an independent copy of the current game state."""
        copy = TicTacToeGame(starting_player=self.starting_player)
        copy.board = self.board.copy()
        copy.current_turn = self.current_turn
        copy.winner = self.winner
        copy.winning_line = self.winning_line
        copy.is_draw = self.is_draw
        copy.game_over = self.game_over
        copy.move_history = self.move_history.copy()
        return copy

    def _evaluate_board_state(self) -> None:
        """Update winner, winning_line, is_draw, and game_over flags."""
        winner, line = check_winner_on_board(self.board)
        if winner is not None:
            self.winner = winner
            self.winning_line = line
            self.is_draw = False
            self.game_over = True
        elif self.is_board_full():
            self.winner = None
            self.winning_line = None
            self.is_draw = True
            self.game_over = True
        else:
            self.winner = None
            self.winning_line = None
            self.is_draw = False
            self.game_over = False
