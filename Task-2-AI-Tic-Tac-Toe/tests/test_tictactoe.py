"""Comprehensive test suite for game logic, Minimax Alpha-Beta AI, and Tkinter GUI."""

from __future__ import annotations

import os
import sys
import tkinter as tk
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai import MinimaxAI
from game import AI, EMPTY, HUMAN, WINNING_COMBINATIONS, TicTacToeGame
from main import Theme, TicTacToeApp


class TestGameLogic(unittest.TestCase):
    """Tests for board state, win/draw detection, invalid moves, and reset."""

    def test_horizontal_vertical_diagonal_wins_human_and_ai(self) -> None:
        """Verify all 8 winning lines are detected for both Human (X) and AI (O)."""
        for line in WINNING_COMBINATIONS:
            with self.subTest(player=HUMAN, line=line):
                game = TicTacToeGame(starting_player=HUMAN)
                other_cells = [i for i in range(9) if i not in line]
                # Interleave X on `line` and O on `other_cells`
                self.assertTrue(game.make_move(line[0], HUMAN))
                self.assertTrue(game.make_move(other_cells[0], AI))
                self.assertTrue(game.make_move(line[1], HUMAN))
                self.assertTrue(game.make_move(other_cells[1], AI))
                self.assertTrue(game.make_move(line[2], HUMAN))
                self.assertTrue(game.game_over)
                self.assertEqual(game.winner, HUMAN)
                self.assertEqual(game.winning_line, line)
                self.assertFalse(game.is_draw)

            with self.subTest(player=AI, line=line):
                game = TicTacToeGame(starting_player=AI)
                other_cells = [i for i in range(9) if i not in line]
                self.assertTrue(game.make_move(line[0], AI))
                self.assertTrue(game.make_move(other_cells[0], HUMAN))
                self.assertTrue(game.make_move(line[1], AI))
                self.assertTrue(game.make_move(other_cells[1], HUMAN))
                self.assertTrue(game.make_move(line[2], AI))
                self.assertTrue(game.game_over)
                self.assertEqual(game.winner, AI)
                self.assertEqual(game.winning_line, line)
                self.assertFalse(game.is_draw)

    def test_draw_condition(self) -> None:
        """Verify a full board without a 3-in-a-row triggers a draw."""
        game = TicTacToeGame(starting_player=HUMAN)
        # X O X / X O O / O X X -> Draw
        moves = [
            (0, HUMAN),
            (1, AI),
            (2, HUMAN),
            (4, AI),
            (3, HUMAN),
            (5, AI),
            (7, HUMAN),
            (6, AI),
            (8, HUMAN),
        ]
        for idx, player in moves:
            self.assertTrue(game.make_move(idx, player))

        self.assertTrue(game.game_over)
        self.assertTrue(game.is_draw)
        self.assertIsNone(game.winner)
        self.assertIsNone(game.winning_line)
        self.assertEqual(game.get_available_moves(), [])

    def test_invalid_moves_rejected(self) -> None:
        """Verify occupied cells, out-of-range indices, wrong turns, and post-game moves fail."""
        game = TicTacToeGame(starting_player=HUMAN)
        self.assertTrue(game.make_move(4, HUMAN))

        # Occupied cell
        self.assertFalse(game.make_move(4, AI))
        # Wrong player turn
        self.assertFalse(game.make_move(0, HUMAN))
        # Out-of-range cells
        self.assertFalse(game.make_move(-1, AI))
        self.assertFalse(game.make_move(9, AI))

        # Complete a win for AI? Let's complete a win for Human
        game = TicTacToeGame(starting_player=HUMAN)
        for idx, p in [(0, HUMAN), (3, AI), (1, HUMAN), (4, AI), (2, HUMAN)]:
            self.assertTrue(game.make_move(idx, p))

        self.assertTrue(game.game_over)
        # Any move after game over must be rejected
        self.assertFalse(game.make_move(5, AI))
        self.assertFalse(game.make_move(6, HUMAN))

    def test_restart_resets_game_state(self) -> None:
        """Verify reset() clears the board, history, and outcome flags."""
        game = TicTacToeGame(starting_player=HUMAN)
        for idx, p in [(0, HUMAN), (3, AI), (1, HUMAN), (4, AI), (2, HUMAN)]:
            game.make_move(idx, p)
        self.assertTrue(game.game_over)

        game.reset()
        self.assertEqual(game.board, [EMPTY] * 9)
        self.assertEqual(game.current_turn, HUMAN)
        self.assertIsNone(game.winner)
        self.assertIsNone(game.winning_line)
        self.assertFalse(game.is_draw)
        self.assertFalse(game.game_over)
        self.assertEqual(game.move_history, [])


class TestMinimaxAlphaBetaAI(unittest.TestCase):
    """Tests for AI optimality, Alpha-Beta pruning, and unbeatability."""

    def setUp(self) -> None:
        self.ai = MinimaxAI(ai_player=AI, human_player=HUMAN)

    def test_ai_takes_immediate_win_over_block(self) -> None:
        """AI must take an immediate winning move even if Human also threatens a win."""
        game = TicTacToeGame(starting_player=AI)
        # X threatens row 0 (0, 1, _), O can win immediately on row 1 (3, 4, 5)
        game.board = [
            HUMAN, HUMAN, EMPTY,
            AI, AI, EMPTY,
            HUMAN, EMPTY, EMPTY,
        ]
        game.current_turn = AI
        best = self.ai.find_best_move(game)
        self.assertEqual(best, 5)

    def test_ai_blocks_immediate_human_win(self) -> None:
        """AI must block when Human is one move away from winning."""
        game = TicTacToeGame(starting_player=AI)
        # X threatens diagonal (0, 4, 8)
        game.board = [
            HUMAN, EMPTY, EMPTY,
            EMPTY, HUMAN, EMPTY,
            AI, EMPTY, EMPTY,
        ]
        game.current_turn = AI
        best = self.ai.find_best_move(game)
        self.assertEqual(best, 8)

    def test_alpha_beta_pruning_reduces_nodes_with_identical_score(self) -> None:
        """Alpha-Beta Pruning must evaluate fewer nodes than plain Minimax with same score."""
        game = TicTacToeGame(starting_player=HUMAN)
        game.make_move(0, HUMAN)  # Human opens at top-left corner

        move_ab = self.ai.find_best_move(game, use_alpha_beta=True)
        stats_ab = self.ai.last_stats

        move_plain = self.ai.find_best_move(game, use_alpha_beta=False)
        stats_plain = self.ai.last_stats

        self.assertIsNotNone(stats_ab)
        self.assertIsNotNone(stats_plain)
        self.assertEqual(stats_ab.best_score, stats_plain.best_score)
        self.assertEqual(move_ab, move_plain)
        self.assertGreater(stats_ab.pruned_branches, 0)
        self.assertLess(stats_ab.nodes_evaluated, stats_plain.nodes_evaluated)

    def test_ai_never_loses_against_all_possible_human_move_sequences(self) -> None:
        """Exhaustively explore EVERY legal human move sequence; AI must have 0 losses."""
        outcomes = {"ai_wins": 0, "draws": 0, "human_wins": 0}
        # Memoize AI best moves by board key to make exhaustive tree traversal instant.
        ai_cache: dict[tuple[str, ...], int] = {}

        def explore_human_turn(game: TicTacToeGame) -> None:
            if game.game_over:
                if game.winner == HUMAN:
                    outcomes["human_wins"] += 1
                elif game.winner == AI:
                    outcomes["ai_wins"] += 1
                else:
                    outcomes["draws"] += 1
                return

            for human_move in game.get_available_moves():
                branch = game.clone()
                branch.make_move(human_move, HUMAN)
                if branch.game_over:
                    if branch.winner == HUMAN:
                        outcomes["human_wins"] += 1
                    elif branch.winner == AI:
                        outcomes["ai_wins"] += 1
                    else:
                        outcomes["draws"] += 1
                    continue

                board_key = tuple(branch.board)
                if board_key not in ai_cache:
                    ai_move = self.ai.find_best_move(branch)
                    self.assertIsNotNone(ai_move)
                    ai_cache[board_key] = ai_move  # type: ignore[assignment]

                branch.make_move(ai_cache[board_key], AI)
                explore_human_turn(branch)

        # Case 1: Human starts first (standard gameplay)
        explore_human_turn(TicTacToeGame(starting_player=HUMAN))

        # Case 2: AI starts first
        ai_first = TicTacToeGame(starting_player=AI)
        first_ai_move = self.ai.find_best_move(ai_first)
        self.assertIsNotNone(first_ai_move)
        ai_first.make_move(first_ai_move, AI)  # type: ignore[arg-type]
        explore_human_turn(ai_first)

        self.assertEqual(outcomes["human_wins"], 0)
        self.assertGreater(outcomes["ai_wins"], 0)
        self.assertGreater(outcomes["draws"], 0)


class TestTkinterGUI(unittest.TestCase):
    """Integration tests for the Tkinter GUI controller."""

    def setUp(self) -> None:
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = TicTacToeApp(self.root)
        # Keep AI_THINK_DELAY_MS synchronous-fast in tests if needed via direct call
        self.app.AI_THINK_DELAY_MS = 1

    def tearDown(self) -> None:
        self.app._cancel_pending_ai()
        self.root.destroy()

    def test_gui_human_move_triggers_ai_and_blocks_occupied_cell(self) -> None:
        """Clicking an empty cell places X and AI responds with O; occupied click ignored."""
        self.app.handle_cell_click(0)
        self.assertEqual(self.app.game.board[0], HUMAN)
        self.assertEqual(self.app.cell_buttons[0].cget("text"), HUMAN)

        # Execute pending AI turn directly
        self.app._cancel_pending_ai()
        self.app._ai_thinking = True
        self.app._execute_ai_turn()

        self.assertEqual(self.app.game.board.count(AI), 1)
        ai_idx = self.app.game.board.index(AI)
        self.assertEqual(self.app.cell_buttons[ai_idx].cget("text"), AI)

        # Clicking occupied cell 0 must be ignored
        before_board = self.app.game.board.copy()
        self.app.handle_cell_click(0)
        self.assertEqual(self.app.game.board, before_board)

    def test_gui_restart_and_new_game_scoreboard_behavior(self) -> None:
        """Restart preserves scoreboard; New Game resets board and scoreboard."""
        # Play to a known AI win on GUI
        # X: 1, O: 4 (center), X: 2, O: 0 (block), X: 7, O: 8 -> O wins diagonal (0,4,8)
        self.app.game.make_move(1, HUMAN)
        self.app.game.make_move(4, AI)
        self.app.game.make_move(2, HUMAN)
        self.app.game.make_move(0, AI)
        self.app.handle_cell_click(7)
        self.app._cancel_pending_ai()
        self.app._ai_thinking = True
        self.app._execute_ai_turn()

        self.assertTrue(self.app.game.game_over)
        self.assertEqual(self.app.game.winner, AI)
        self.assertEqual(self.app.scores["ai"], 1)
        self.assertEqual(self.app.ai_score_var.get(), "1")

        # Verify winning cell highlight
        for idx in self.app.game.winning_line:  # type: ignore[union-attr]
            self.assertEqual(self.app.cell_buttons[idx].cget("bg"), Theme.WIN_O_BG)

        # Restart Game keeps AI score = 1 and clears board
        self.app.restart_game()
        self.assertEqual(self.app.game.board, [EMPTY] * 9)
        self.assertFalse(self.app.game.game_over)
        self.assertEqual(self.app.scores["ai"], 1)
        self.assertEqual(self.app.ai_score_var.get(), "1")

        # New Game resets scoreboard back to 0
        self.app.new_game()
        self.assertEqual(self.app.scores, {"human": 0, "ai": 0, "draws": 0})
        self.assertEqual(self.app.human_score_var.get(), "0")
        self.assertEqual(self.app.draw_score_var.get(), "0")
        self.assertEqual(self.app.ai_score_var.get(), "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
