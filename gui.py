"""HybridChess graphical desktop interface (pygame + python-chess).

Run baseline: python gui.py
Run with neural evaluator: python gui.py --neural
"""
from __future__ import annotations

import argparse
import queue
import threading

import chess
import pygame

from evaluation import set_neural_evaluation, neural_evaluation_status
from search import find_best_move

WIDTH, HEIGHT = 900, 720
BOARD_SIZE = 640
SQ = BOARD_SIZE // 8
BOARD_X, BOARD_Y = 24, 40
PANEL_X = BOARD_X + BOARD_SIZE + 24
LIGHT = (238, 216, 181)
DARK = (181, 136, 99)
HIGHLIGHT = (246, 246, 105, 115)
LAST_MOVE = (246, 246, 105, 90)
LEGAL_DOT = (30, 105, 65)
BG = (34, 37, 42)
WHITE_PIECE = (250, 249, 240)
BLACK_PIECE = (28, 29, 32)
PIECE_SYMBOLS = {
    chess.PAWN: "♟", chess.KNIGHT: "♞", chess.BISHOP: "♝",
    chess.ROOK: "♜", chess.QUEEN: "♛", chess.KING: "♚",
}


class HybridChessGUI:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("HybridChess")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.title_font = pygame.font.SysFont("segoeui", 30, bold=True)
        self.font = pygame.font.SysFont("segoeui", 20)
        self.small_font = pygame.font.SysFont("segoeui", 16)
        self.piece_font = pygame.font.SysFont("segoeuisymbol", 62)
        self.board = chess.Board()
        self.history: list[chess.Board] = [self.board.copy()]
        self.selected: chess.Square | None = None
        self.legal_targets: list[chess.Move] = []
        self.dragging = False
        self.drag_pos = (0, 0)
        self.human_color = chess.WHITE
        self.engine_depth = 3
        self.engine_thinking = False
        self.result_queue: queue.Queue[tuple[chess.Move | None, str | None]] = queue.Queue()
        self.last_engine_move: chess.Move | None = None
        self.status = "White to move"
        self.running = True
        self.start_engine_if_needed()

    def start_engine_if_needed(self) -> None:
        if self.board.is_game_over() or self.board.turn == self.human_color or self.engine_thinking:
            return
        self.engine_thinking = True
        self.status = "HybridChess is thinking..."
        snapshot = self.board.copy()
        def worker() -> None:
            try:
                move = find_best_move(snapshot, max_depth=self.engine_depth)
                self.result_queue.put((move, None))
            except Exception as exc:
                self.result_queue.put((None, str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll_engine(self) -> None:
        try:
            move, error = self.result_queue.get_nowait()
        except queue.Empty:
            return
        self.engine_thinking = False
        if error:
            self.status = "Engine error: " + error
        elif move is not None and move in self.board.legal_moves:
            self.board.push(move)
            self.history.append(self.board.copy())
            self.last_engine_move = move
            self.selected = None
            self.status = "HybridChess played " + self.board.peek().uci()
        self.update_status()

    def update_status(self) -> None:
        if self.board.is_checkmate():
            self.status = ("White" if self.board.turn == chess.BLACK else "Black") + " wins by checkmate"
        elif self.board.is_stalemate():
            self.status = "Draw by stalemate"
        elif self.board.is_insufficient_material():
            self.status = "Draw: insufficient material"
        elif self.board.can_claim_draw():
            self.status = ("White" if self.board.turn else "Black") + " to move (draw claim available)"
        elif not self.engine_thinking:
            self.status = ("White" if self.board.turn else "Black") + " to move"

    def square_at(self, pos: tuple[int, int]) -> chess.Square | None:
        x, y = pos
        if not (BOARD_X <= x < BOARD_X + BOARD_SIZE and BOARD_Y <= y < BOARD_Y + BOARD_SIZE):
            return None
        file = (x - BOARD_X) // SQ
        rank_from_top = (y - BOARD_Y) // SQ
        rank = 7 - rank_from_top
        if self.human_color == chess.BLACK:
            file, rank = 7 - file, 7 - rank
        return chess.square(file, rank)

    def square_rect(self, square: chess.Square) -> pygame.Rect:
        file, rank = chess.square_file(square), chess.square_rank(square)
        if self.human_color == chess.BLACK:
            file, rank = 7 - file, 7 - rank
        return pygame.Rect(BOARD_X + file * SQ, BOARD_Y + (7 - rank) * SQ, SQ, SQ)

    def try_move(self, move: chess.Move) -> None:
        if move not in self.board.legal_moves:
            return
        self.board.push(move)
        self.history.append(self.board.copy())
        self.selected = None
        self.legal_targets.clear()
        self.dragging = False
        self.update_status()
        self.start_engine_if_needed()

    def begin_drag(self, pos: tuple[int, int]) -> None:
        if self.engine_thinking or self.board.turn != self.human_color or self.board.is_game_over():
            return
        square = self.square_at(pos)
        if square is None:
            return
        piece = self.board.piece_at(square)
        if piece and piece.color == self.human_color:
            self.selected = square
            self.legal_targets = [m for m in self.board.legal_moves if m.from_square == square]
            self.dragging = True
            self.drag_pos = pos

    def end_drag(self, pos: tuple[int, int]) -> None:
        if not self.dragging or self.selected is None:
            self.handle_click(pos)
            self.dragging = False
            return
        target = self.square_at(pos)
        if target is not None:
            candidates = [m for m in self.legal_targets if m.to_square == target]
            if candidates:
                move = next((m for m in candidates if m.promotion == chess.QUEEN), candidates[0])
                self.try_move(move)
                return
        self.dragging = False
        self.drag_pos = (0, 0)

    def handle_click(self, pos: tuple[int, int]) -> None:
        if self.engine_thinking or self.board.turn != self.human_color or self.board.is_game_over():
            return
        square = self.square_at(pos)
        if square is None:
            return
        piece = self.board.piece_at(square)
        if self.selected is None:
            if piece and piece.color == self.human_color:
                self.selected = square
                self.legal_targets = [m for m in self.board.legal_moves if m.from_square == square]
            return
        candidates = [m for m in self.legal_targets if m.to_square == square]
        if candidates:
            move = next((m for m in candidates if m.promotion == chess.QUEEN), candidates[0])
            self.try_move(move)
        elif piece and piece.color == self.human_color:
            self.selected = square
            self.legal_targets = [m for m in self.board.legal_moves if m.from_square == square]
        else:
            self.selected = None
            self.legal_targets.clear()

    def undo(self) -> None:
        if self.engine_thinking:
            return
        plies = 1
        if len(self.history) >= 3:
            plies = 2
        for _ in range(min(plies, len(self.history) - 1)):
            self.history.pop()
        self.board = self.history[-1].copy()
        self.last_engine_move = self.board.peek() if self.board.move_stack else None
        self.selected = None
        self.legal_targets.clear()
        self.update_status()
        self.start_engine_if_needed()

    def restart(self) -> None:
        if self.engine_thinking:
            return
        self.board = chess.Board()
        self.history = [self.board.copy()]
        self.last_engine_move = None
        self.selected = None
        self.legal_targets.clear()
        self.status = "New game"
        self.start_engine_if_needed()

    def draw_board(self) -> None:
        for rank in range(8):
            for file in range(8):
                square = chess.square(file, 7 - rank)
                rect = pygame.Rect(BOARD_X + file * SQ, BOARD_Y + rank * SQ, SQ, SQ)
                color = LIGHT if (file + rank) % 2 == 0 else DARK
                pygame.draw.rect(self.screen, color, rect)
                if self.last_engine_move and square in (self.last_engine_move.from_square, self.last_engine_move.to_square):
                    overlay = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
                    overlay.fill(LAST_MOVE)
                    self.screen.blit(overlay, rect)
                if self.selected == square:
                    overlay = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
                    overlay.fill(HIGHLIGHT)
                    self.screen.blit(overlay, rect)
                if file == 0:
                    label = self.small_font.render(str(8-rank), True, DARK if color == LIGHT else LIGHT)
                    self.screen.blit(label, (rect.x + 4, rect.y + 2))
                if rank == 7:
                    label = self.small_font.render("abcdefgh"[file], True, DARK if color == LIGHT else LIGHT)
                    self.screen.blit(label, (rect.right - 15, rect.bottom - 20))

        for move in self.legal_targets:
            rect = self.square_rect(move.to_square)
            center = rect.center
            if self.board.piece_at(move.to_square):
                pygame.draw.circle(self.screen, LEGAL_DOT, center, SQ // 2 - 5, 5)
            else:
                pygame.draw.circle(self.screen, LEGAL_DOT, center, 10)

        for square, piece in self.board.piece_map().items():
            if self.dragging and square == self.selected:
                continue
            rect = self.square_rect(square)
            color = WHITE_PIECE if piece.color else BLACK_PIECE
            glyph = PIECE_SYMBOLS[piece.piece_type]
            outline = self.piece_font.render(glyph, True, (30, 30, 30))
            face = self.piece_font.render(glyph, True, color)
            self.screen.blit(outline, outline.get_rect(center=(rect.centerx + 1, rect.centery + 2)))
            self.screen.blit(face, face.get_rect(center=rect.center))

        if self.dragging and self.selected is not None:
            piece = self.board.piece_at(self.selected)
            if piece:
                glyph = PIECE_SYMBOLS[piece.piece_type]
                face = self.piece_font.render(glyph, True, WHITE_PIECE if piece.color else BLACK_PIECE)
                self.screen.blit(face, face.get_rect(center=self.drag_pos))

    def draw_panel(self) -> None:
        self.screen.blit(self.title_font.render("HybridChess", True, (245, 245, 245)), (PANEL_X, 44))
        enabled, weight, _ = neural_evaluation_status()
        evaluator = f"Evaluator: Neural blend {weight:.0%}" if enabled else "Evaluator: Handcrafted baseline"
        lines = [
            f"Human: {'White' if self.human_color else 'Black'}",
            f"Search depth: {self.engine_depth}",
            evaluator,
            "",
            self.status,
            "",
            "Controls",
            "Click/drag pieces to move",
            "U: undo",
            "R: restart",
            "C: change side (new game)",
            "+ / -: search depth",
            "Esc: quit",
        ]
        y = 100
        for line in lines:
            color = (235, 235, 235) if line else BG
            surface = self.font.render(line, True, color)
            self.screen.blit(surface, (PANEL_X, y))
            y += 34 if line else 18
        if self.board.is_check():
            self.screen.blit(self.font.render("CHECK", True, (255, 100, 100)), (PANEL_X, HEIGHT - 92))
        if self.board.is_game_over():
            self.screen.blit(self.font.render("Result: " + self.board.result(), True, (255, 220, 120)), (PANEL_X, HEIGHT - 55))

    def change_side(self) -> None:
        if self.engine_thinking:
            return
        self.human_color = not self.human_color
        self.restart()

    def run(self) -> None:
        while self.running:
            self.poll_engine()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_u:
                        self.undo()
                    elif event.key == pygame.K_r:
                        self.restart()
                    elif event.key == pygame.K_c:
                        self.change_side()
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        self.engine_depth = min(8, self.engine_depth + 1)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.engine_depth = max(1, self.engine_depth - 1)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.begin_drag(event.pos)
                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    self.drag_pos = event.pos
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.end_drag(event.pos)
            self.screen.fill(BG)
            self.draw_board()
            self.draw_panel()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="HybridChess graphical interface")
    parser.add_argument("--neural", action="store_true", help="enable the trained value network")
    parser.add_argument("--checkpoint", default="models/teacher_all/latest.pt")
    parser.add_argument("--neural-weight", type=float, default=0.15,
                        help="neural blend weight from 0.0 to 1.0")
    args = parser.parse_args()
    if args.neural:
        set_neural_evaluation(True, args.checkpoint, args.neural_weight)
        print(f"Neural evaluation enabled: {args.checkpoint} (weight {args.neural_weight:.0%})")
    HybridChessGUI().run()


if __name__ == "__main__":
    main()
