"""Unbeatable Tic-Tac-Toe AI powered by Minimax with Alpha-Beta Pruning."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

from game import AI, EMPTY, HUMAN, TicTacToeGame, check_winner_on_board

# Strategic cell evaluation order: center first, then corners, then edges.
# Ordering moves from strongest to weakest maximizes Alpha-Beta pruning cutoffs
# while remaining 100% deterministic (never random).
STRATEGIC_MOVE_ORDER: tuple[int, ...] = (4, 0, 2, 6, 8, 1, 3, 5, 7)


@dataclass
class SearchStats:
    """Telemetry captured during a single AI move search."""

    best_move: Optional[int]
    best_score: float
    nodes_evaluated: int
    pruned_branches: int
    elapsed_ms: float


class MinimaxAI:
    """Optimal Tic-Tac-Toe agent using Minimax search with Alpha-Beta Pruning.

    Scoring convention (from the AI's perspective):
        + (10 - depth) : AI wins (prefers winning in fewer plies)
        - (10 - depth) : Human wins (prefers delaying losses as long as possible)
        0              : Draw

    Because Tic-Tac-Toe is a zero-sum, finite, deterministic game with perfect
    information, searching the full game tree with Alpha-Beta Pruning guarantees
    that the AI will never lose against any legal sequence of human moves.
    """

    def __init__(self, ai_player: str = AI, human_player: str = HUMAN) -> None:
        if ai_player == human_player:
            raise ValueError("ai_player and human_player must use distinct symbols.")
        self.ai_player = ai_player
        self.human_player = human_player
        self.last_stats: Optional[SearchStats] = None

    def find_best_move(
        self,
        game: TicTacToeGame,
        use_alpha_beta: bool = True,
    ) -> Optional[int]:
        """Compute and return the optimal cell index (0-8) for the AI player.

        Args:
            game: Current TicTacToeGame instance.
            use_alpha_beta: Enables Alpha-Beta Pruning when True (default).
                Can be toggled off in tests to benchmark pruning savings.

        Returns:
            Optimal cell index (0-8), or None if the game is already over
            or no legal moves remain.
        """
        if game.game_over:
            self.last_stats = SearchStats(
                best_move=None,
                best_score=0.0,
                nodes_evaluated=0,
                pruned_branches=0,
                elapsed_ms=0.0,
            )
            return None

        board = game.board.copy()
        ordered_moves = [idx for idx in STRATEGIC_MOVE_ORDER if board[idx] == EMPTY]
        if not ordered_moves:
            return None

        start_ns = time.perf_counter_ns()
        self._nodes_evaluated = 0
        self._pruned_branches = 0

        best_move: Optional[int] = None
        best_score = -math.inf
        alpha = -math.inf
        beta = math.inf

        # Evaluate each candidate root move by simulating the AI placing its mark
        # and then calling Minimax for the Human (minimizing) player's response.
        for move in ordered_moves:
            board[move] = self.ai_player
            score = self._minimax(
                board=board,
                depth=1,
                is_maximizing=False,
                alpha=alpha,
                beta=beta,
                use_alpha_beta=use_alpha_beta,
            )
            board[move] = EMPTY

            if score > best_score:
                best_score = score
                best_move = move

            if use_alpha_beta:
                # Raise the maximizing lower bound at the root so subsequent
                # branches that cannot beat best_score are pruned early.
                alpha = max(alpha, best_score)

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        self.last_stats = SearchStats(
            best_move=best_move,
            best_score=best_score,
            nodes_evaluated=self._nodes_evaluated,
            pruned_branches=self._pruned_branches,
            elapsed_ms=elapsed_ms,
        )
        return best_move

    def _minimax(
        self,
        board: list[str],
        depth: int,
        is_maximizing: bool,
        alpha: float,
        beta: float,
        use_alpha_beta: bool = True,
    ) -> float:
        """Recursively evaluate game states via Minimax with Alpha-Beta Pruning.

        Args:
            board: Mutable 9-element board list being explored in-place.
            depth: Current search ply depth from the root move.
            is_maximizing: True when simulating the AI's turn, False for Human's.
            alpha: Best guaranteed score for the maximizing player (AI) along path.
            beta: Best guaranteed score for the minimizing player (Human) along path.
            use_alpha_beta: Whether to prune branches when beta <= alpha.

        Returns:
            Exact Minimax utility value of the current board state.
        """
        self._nodes_evaluated += 1

        # Base case 1: Check for a terminal win/loss state.
        winner, _ = check_winner_on_board(board)
        if winner == self.ai_player:
            return float(10 - depth)
        if winner == self.human_player:
            return float(depth - 10)

        # Base case 2: Board full with no winner -> Draw.
        if EMPTY not in board:
            return 0.0

        available_moves = [idx for idx in STRATEGIC_MOVE_ORDER if board[idx] == EMPTY]

        if is_maximizing:
            best_score = -math.inf
            for move in available_moves:
                board[move] = self.ai_player
                score = self._minimax(
                    board, depth + 1, False, alpha, beta, use_alpha_beta
                )
                board[move] = EMPTY

                if score > best_score:
                    best_score = score

                if use_alpha_beta:
                    alpha = max(alpha, best_score)
                    # Beta cutoff: the minimizing parent already has a better
                    # (lower) alternative, so it will never allow this branch.
                    if beta <= alpha:
                        self._pruned_branches += 1
                        break
            return best_score

        best_score = math.inf
        for move in available_moves:
            board[move] = self.human_player
            score = self._minimax(
                board, depth + 1, True, alpha, beta, use_alpha_beta
            )
            board[move] = EMPTY

            if score < best_score:
                best_score = score

            if use_alpha_beta:
                beta = min(beta, best_score)
                # Alpha cutoff: the maximizing parent already has a better
                # (higher) alternative, so it will never choose this branch.
                if beta <= alpha:
                    self._pruned_branches += 1
                    break
        return best_score
