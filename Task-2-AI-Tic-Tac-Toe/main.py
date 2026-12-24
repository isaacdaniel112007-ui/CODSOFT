"""Modern dark-themed Tkinter GUI for the AI Tic-Tac-Toe Game."""

from __future__ import annotations

import os
import tkinter as tk
from typing import Optional

from ai import MinimaxAI
from game import AI, EMPTY, HUMAN, TicTacToeGame


class Theme:
    """Dark-theme palette with blue and purple accents."""

    BG_ROOT = "#090D16"
    BG_CARD = "#111827"
    BG_CARD_ELEVATED = "#162033"
    BORDER_SUBTLE = "#243047"

    BG_CELL = "#1A243B"
    BG_CELL_HOVER = "#243252"
    BG_CELL_OCCUPIED = "#131B2E"
    BG_CELL_DIM = "#101726"

    TEXT_PRIMARY = "#F8FAFC"
    TEXT_SECONDARY = "#CBD5E1"
    TEXT_MUTED = "#94A3B8"

    ACCENT_BLUE = "#3B82F6"
    ACCENT_BLUE_HOVER = "#2563EB"
    ACCENT_BLUE_SOFT = "#1E3A8A"
    SYMBOL_X = "#60A5FA"

    ACCENT_PURPLE = "#9333EA"
    ACCENT_PURPLE_HOVER = "#7E22CE"
    ACCENT_PURPLE_SOFT = "#4C1D95"
    SYMBOL_O = "#C084FC"

    WIN_X_BG = "#1E3A8A"
    WIN_X_BORDER = "#60A5FA"
    WIN_X_FG = "#DBEAFE"

    WIN_O_BG = "#4C1D95"
    WIN_O_BORDER = "#C084FC"
    WIN_O_FG = "#F3E8FF"

    DRAW_BG = "#1E293B"
    DRAW_BORDER = "#475569"


class TicTacToeApp:
    """Tkinter application controller for Human vs. Unbeatable Minimax AI."""

    AI_THINK_DELAY_MS = 180

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.game = TicTacToeGame(starting_player=HUMAN)
        self.ai = MinimaxAI(ai_player=AI, human_player=HUMAN)

        self.scores: dict[str, int] = {
            "human": 0,
            "ai": 0,
            "draws": 0,
        }
        self._ai_thinking = False
        self._pending_ai_job: Optional[str] = None

        self.cell_frames: list[tk.Frame] = []
        self.cell_buttons: list[tk.Button] = []

        self._configure_window()
        self._build_layout()
        self._refresh_ui()

    def _configure_window(self) -> None:
        """Configure main window geometry, title, colors, and icon."""
        self.root.title("AI Tic-Tac-Toe • Minimax & Alpha-Beta Pruning")
        self.root.configure(bg=Theme.BG_ROOT)

        width, height = 520, 740
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, (screen_h - height) // 2)
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")
        self.root.minsize(440, 640)

        # Make root responsive so content stays centered and scales cleanly.
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        icon_path = os.path.join(os.path.dirname(__file__), "assets", "icon.png")
        if os.path.exists(icon_path):
            try:
                self._icon_image = tk.PhotoImage(file=icon_path)
                self.root.iconphoto(True, self._icon_image)
            except tk.TclError:
                pass

    def _build_layout(self) -> None:
        """Create the card-based dark UI hierarchy."""
        self.container = tk.Frame(self.root, bg=Theme.BG_ROOT, padx=22, pady=18)
        self.container.grid(row=0, column=0, sticky="nsew")
        self.container.grid_columnconfigure(0, weight=1)
        self.container.grid_rowconfigure(3, weight=1)

        self._build_header_card()
        self._build_scoreboard_card()
        self._build_status_card()
        self._build_board_card()
        self._build_controls_card()

    def _build_header_card(self) -> None:
        """Build the title and algorithm badge header."""
        header = tk.Frame(self.container, bg=Theme.BG_ROOT)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)

        title = tk.Label(
            header,
            text="AI TIC-TAC-TOE",
            font=("Segoe UI", 22, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_ROOT,
        )
        title.grid(row=0, column=0)

        subtitle = tk.Label(
            header,
            text="MINIMAX  •  ALPHA-BETA PRUNING  •  UNBEATABLE AI",
            font=("Segoe UI", 9, "bold"),
            fg=Theme.SYMBOL_O,
            bg=Theme.BG_ROOT,
        )
        subtitle.grid(row=1, column=0, pady=(2, 0))

    def _build_scoreboard_card(self) -> None:
        """Build the 3-column scoreboard card for Human, Draws, and AI."""
        score_wrapper = tk.Frame(
            self.container,
            bg=Theme.BG_CARD,
            highlightbackground=Theme.BORDER_SUBTLE,
            highlightthickness=1,
            padx=12,
            pady=12,
        )
        score_wrapper.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        for col in range(3):
            score_wrapper.grid_columnconfigure(col, weight=1, uniform="score_col")

        self.human_score_var = tk.StringVar(value="0")
        self.draw_score_var = tk.StringVar(value="0")
        self.ai_score_var = tk.StringVar(value="0")

        self._create_score_tile(
            parent=score_wrapper,
            col=0,
            label="YOU (X)",
            value_var=self.human_score_var,
            accent=Theme.SYMBOL_X,
            padx=(0, 6),
        )
        self._create_score_tile(
            parent=score_wrapper,
            col=1,
            label="DRAWS",
            value_var=self.draw_score_var,
            accent=Theme.TEXT_SECONDARY,
            padx=(6, 6),
        )
        self._create_score_tile(
            parent=score_wrapper,
            col=2,
            label="AI (O)",
            value_var=self.ai_score_var,
            accent=Theme.SYMBOL_O,
            padx=(6, 0),
        )

    def _create_score_tile(
        self,
        parent: tk.Frame,
        col: int,
        label: str,
        value_var: tk.StringVar,
        accent: str,
        padx: tuple[int, int],
    ) -> None:
        """Create an individual scoreboard card tile."""
        tile = tk.Frame(
            parent,
            bg=Theme.BG_CARD_ELEVATED,
            highlightbackground=Theme.BORDER_SUBTLE,
            highlightthickness=1,
            pady=8,
        )
        tile.grid(row=0, column=col, sticky="ew", padx=padx)

        tk.Label(
            tile,
            text=label,
            font=("Segoe UI", 9, "bold"),
            fg=accent,
            bg=Theme.BG_CARD_ELEVATED,
        ).pack()

        tk.Label(
            tile,
            textvariable=value_var,
            font=("Segoe UI", 20, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD_ELEVATED,
        ).pack(pady=(2, 0))

    def _build_status_card(self) -> None:
        """Build the turn indicator and game result announcement banner."""
        self.status_card = tk.Frame(
            self.container,
            bg=Theme.BG_CARD,
            highlightbackground=Theme.ACCENT_BLUE,
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        self.status_card.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        self.status_card.grid_columnconfigure(0, weight=1)

        self.status_title_var = tk.StringVar()
        self.status_detail_var = tk.StringVar()

        self.status_title_label = tk.Label(
            self.status_card,
            textvariable=self.status_title_var,
            font=("Segoe UI", 13, "bold"),
            fg=Theme.SYMBOL_X,
            bg=Theme.BG_CARD,
        )
        self.status_title_label.grid(row=0, column=0)

        self.status_detail_label = tk.Label(
            self.status_card,
            textvariable=self.status_detail_var,
            font=("Segoe UI", 9),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_CARD,
        )
        self.status_detail_label.grid(row=1, column=0, pady=(2, 0))

    def _build_board_card(self) -> None:
        """Build the 3x3 interactive Tic-Tac-Toe board inside a card."""
        board_card = tk.Frame(
            self.container,
            bg=Theme.BG_CARD,
            highlightbackground=Theme.BORDER_SUBTLE,
            highlightthickness=1,
            padx=14,
            pady=14,
        )
        board_card.grid(row=3, column=0, sticky="nsew", pady=(0, 14))

        for i in range(3):
            board_card.grid_rowconfigure(i, weight=1, uniform="board_row")
            board_card.grid_columnconfigure(i, weight=1, uniform="board_col")

        self.cell_frames.clear()
        self.cell_buttons.clear()

        for index in range(9):
            row, col = divmod(index, 3)

            cell_frame = tk.Frame(
                board_card,
                bg=Theme.BG_CELL,
                highlightbackground=Theme.BORDER_SUBTLE,
                highlightthickness=2,
            )
            cell_frame.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
            cell_frame.grid_rowconfigure(0, weight=1)
            cell_frame.grid_columnconfigure(0, weight=1)

            btn = tk.Button(
                cell_frame,
                text="",
                font=("Segoe UI", 38, "bold"),
                bg=Theme.BG_CELL,
                fg=Theme.TEXT_PRIMARY,
                activebackground=Theme.BG_CELL_HOVER,
                activeforeground=Theme.TEXT_PRIMARY,
                relief="flat",
                bd=0,
                cursor="hand2",
                command=lambda idx=index: self.handle_cell_click(idx),
            )
            btn.grid(row=0, column=0, sticky="nsew")

            btn.bind("<Enter>", lambda _e, idx=index: self._on_cell_hover(idx, True))
            btn.bind("<Leave>", lambda _e, idx=index: self._on_cell_hover(idx, False))

            self.cell_frames.append(cell_frame)
            self.cell_buttons.append(btn)

    def _build_controls_card(self) -> None:
        """Build Restart Game and New Game action buttons."""
        controls_frame = tk.Frame(self.container, bg=Theme.BG_ROOT)
        controls_frame.grid(row=4, column=0, sticky="ew")
        controls_frame.grid_columnconfigure(0, weight=1, uniform="ctrl_col")
        controls_frame.grid_columnconfigure(1, weight=1, uniform="ctrl_col")

        self.restart_btn = tk.Button(
            controls_frame,
            text="Restart Game",
            font=("Segoe UI", 11, "bold"),
            bg=Theme.ACCENT_BLUE,
            fg=Theme.TEXT_PRIMARY,
            activebackground=Theme.ACCENT_BLUE_HOVER,
            activeforeground=Theme.TEXT_PRIMARY,
            relief="flat",
            bd=0,
            pady=11,
            cursor="hand2",
            command=self.restart_game,
        )
        self.restart_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.new_game_btn = tk.Button(
            controls_frame,
            text="New Game",
            font=("Segoe UI", 11, "bold"),
            bg=Theme.ACCENT_PURPLE,
            fg=Theme.TEXT_PRIMARY,
            activebackground=Theme.ACCENT_PURPLE_HOVER,
            activeforeground=Theme.TEXT_PRIMARY,
            relief="flat",
            bd=0,
            pady=11,
            cursor="hand2",
            command=self.new_game,
        )
        self.new_game_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        self.restart_btn.bind(
            "<Enter>", lambda _e: self.restart_btn.configure(bg=Theme.ACCENT_BLUE_HOVER)
        )
        self.restart_btn.bind(
            "<Leave>", lambda _e: self.restart_btn.configure(bg=Theme.ACCENT_BLUE)
        )
        self.new_game_btn.bind(
            "<Enter>", lambda _e: self.new_game_btn.configure(bg=Theme.ACCENT_PURPLE_HOVER)
        )
        self.new_game_btn.bind(
            "<Leave>", lambda _e: self.new_game_btn.configure(bg=Theme.ACCENT_PURPLE)
        )

        hint = tk.Label(
            controls_frame,
            text="Restart Game resets the round  •  New Game resets the scoreboard",
            font=("Segoe UI", 8),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_ROOT,
        )
        hint.grid(row=1, column=0, columnspan=2, pady=(8, 0))

    def _on_cell_hover(self, index: int, entering: bool) -> None:
        """Provide smooth hover feedback on valid empty cells during Human turn."""
        if (
            self._ai_thinking
            or self.game.game_over
            or self.game.current_turn != HUMAN
            or not self.game.is_valid_move(index)
        ):
            return

        bg = Theme.BG_CELL_HOVER if entering else Theme.BG_CELL
        border = Theme.ACCENT_BLUE if entering else Theme.BORDER_SUBTLE
        self.cell_buttons[index].configure(bg=bg)
        self.cell_frames[index].configure(bg=bg, highlightbackground=border)

    def handle_cell_click(self, index: int) -> None:
        """Process a human click on board cell `index`."""
        if self._ai_thinking or self.game.game_over:
            return
        if self.game.current_turn != HUMAN:
            return
        if not self.game.make_move(index, HUMAN):
            return

        if self.game.game_over:
            self._record_outcome()
            self._refresh_ui()
            return

        # Lock input briefly and let the UI render X before AI places O.
        self._ai_thinking = True
        self._refresh_ui()
        self._pending_ai_job = self.root.after(
            self.AI_THINK_DELAY_MS, self._execute_ai_turn
        )

    def _execute_ai_turn(self) -> None:
        """Compute and apply the AI's optimal Minimax move."""
        self._pending_ai_job = None
        if self.game.game_over:
            self._ai_thinking = False
            self._refresh_ui()
            return

        best_move = self.ai.find_best_move(self.game)
        if best_move is not None:
            self.game.make_move(best_move, AI)

        self._ai_thinking = False
        if self.game.game_over:
            self._record_outcome()

        self._refresh_ui()

    def _record_outcome(self) -> None:
        """Update scoreboard counters when a round ends."""
        if self.game.winner == HUMAN:
            self.scores["human"] += 1
        elif self.game.winner == AI:
            self.scores["ai"] += 1
        elif self.game.is_draw:
            self.scores["draws"] += 1

    def restart_game(self) -> None:
        """Restart the current round while preserving scoreboard totals."""
        self._cancel_pending_ai()
        self.game.reset(starting_player=HUMAN)
        self.ai.last_stats = None
        self._refresh_ui()

    def new_game(self) -> None:
        """Start a fresh match and reset all scoreboard totals to zero."""
        self._cancel_pending_ai()
        self.scores = {"human": 0, "ai": 0, "draws": 0}
        self.game.reset(starting_player=HUMAN)
        self.ai.last_stats = None
        self._refresh_ui()

    def _cancel_pending_ai(self) -> None:
        """Cancel any scheduled AI move callback safely."""
        if self._pending_ai_job is not None:
            self.root.after_cancel(self._pending_ai_job)
            self._pending_ai_job = None
        self._ai_thinking = False

    def _refresh_ui(self) -> None:
        """Synchronize scoreboard, status banner, and 3x3 board with game state."""
        self.human_score_var.set(str(self.scores["human"]))
        self.draw_score_var.set(str(self.scores["draws"]))
        self.ai_score_var.set(str(self.scores["ai"]))

        self._update_status_banner()
        self._update_board_cells()

    def _update_status_banner(self) -> None:
        """Update status text and card accent colors for turn/outcome state."""
        stats = self.ai.last_stats
        stats_text = ""
        if stats is not None and stats.nodes_evaluated > 0:
            stats_text = (
                f"AI evaluated {stats.nodes_evaluated} states • "
                f"pruned {stats.pruned_branches} branches • "
                f"{stats.elapsed_ms:.2f} ms"
            )

        if self.game.winner == HUMAN:
            self.status_title_var.set("You Win! Congratulations!")
            self.status_detail_var.set("Click Restart Game to play another round.")
            self.status_title_label.configure(fg=Theme.SYMBOL_X)
            self.status_card.configure(highlightbackground=Theme.ACCENT_BLUE)
        elif self.game.winner == AI:
            self.status_title_var.set("AI Wins! Optimal Strategy Prevails")
            self.status_detail_var.set(
                stats_text or "Click Restart Game to challenge the AI again."
            )
            self.status_title_label.configure(fg=Theme.SYMBOL_O)
            self.status_card.configure(highlightbackground=Theme.ACCENT_PURPLE)
        elif self.game.is_draw:
            self.status_title_var.set("It's a Draw! Well Played")
            self.status_detail_var.set(
                stats_text or "Neither side could force a win. Try another round!"
            )
            self.status_title_label.configure(fg=Theme.TEXT_PRIMARY)
            self.status_card.configure(highlightbackground=Theme.DRAW_BORDER)
        elif self._ai_thinking:
            self.status_title_var.set("AI Turn (O) — Thinking...")
            self.status_detail_var.set("Searching optimal response via Alpha-Beta Pruning")
            self.status_title_label.configure(fg=Theme.SYMBOL_O)
            self.status_card.configure(highlightbackground=Theme.ACCENT_PURPLE)
        else:
            self.status_title_var.set("Your Turn (X)")
            self.status_detail_var.set(
                stats_text or "Select any empty square to make your move."
            )
            self.status_title_label.configure(fg=Theme.SYMBOL_X)
            self.status_card.configure(highlightbackground=Theme.ACCENT_BLUE)

    def _update_board_cells(self) -> None:
        """Render X/O symbols, winning highlights, and interactive cursors."""
        winning_line = set(self.game.winning_line or ())

        for idx, btn in enumerate(self.cell_buttons):
            frame = self.cell_frames[idx]
            symbol = self.game.board[idx]

            btn.configure(text=symbol)

            if self.game.winner is not None:
                if idx in winning_line:
                    if self.game.winner == HUMAN:
                        bg, fg, border = (
                            Theme.WIN_X_BG,
                            Theme.WIN_X_FG,
                            Theme.WIN_X_BORDER,
                        )
                    else:
                        bg, fg, border = (
                            Theme.WIN_O_BG,
                            Theme.WIN_O_FG,
                            Theme.WIN_O_BORDER,
                        )
                else:
                    bg = Theme.BG_CELL_DIM
                    fg = (
                        Theme.SYMBOL_X
                        if symbol == HUMAN
                        else Theme.SYMBOL_O
                        if symbol == AI
                        else Theme.TEXT_MUTED
                    )
                    border = Theme.BORDER_SUBTLE
                cursor = "arrow"
            elif self.game.is_draw:
                bg = Theme.DRAW_BG
                fg = Theme.SYMBOL_X if symbol == HUMAN else Theme.SYMBOL_O
                border = Theme.DRAW_BORDER
                cursor = "arrow"
            elif symbol == HUMAN:
                bg = Theme.BG_CELL_OCCUPIED
                fg = Theme.SYMBOL_X
                border = Theme.BORDER_SUBTLE
                cursor = "arrow"
            elif symbol == AI:
                bg = Theme.BG_CELL_OCCUPIED
                fg = Theme.SYMBOL_O
                border = Theme.BORDER_SUBTLE
                cursor = "arrow"
            else:
                bg = Theme.BG_CELL
                fg = Theme.TEXT_PRIMARY
                border = Theme.BORDER_SUBTLE
                cursor = "arrow" if self._ai_thinking else "hand2"

            frame.configure(bg=bg, highlightbackground=border)
            btn.configure(
                bg=bg,
                fg=fg,
                activebackground=bg if symbol != EMPTY or self.game.game_over else Theme.BG_CELL_HOVER,
                activeforeground=fg,
                cursor=cursor,
            )


def main() -> None:
    """Application entry point."""
    root = tk.Tk()
    TicTacToeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
