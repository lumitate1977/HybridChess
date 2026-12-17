"""Handcrafted evaluation used as the initial reliable baseline."""
from __future__ import annotations

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 335,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def evaluate_white(board: chess.Board) -> int:
    """Return a centipawn-like score from White's perspective."""
    if board.is_checkmate():
        return -100_000 if board.turn == chess.WHITE else 100_000
    if board.is_game_over(claim_draw=True):
        return 0

    score = 0
    for piece_type, value in PIECE_VALUES.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value

    # Small center-control bonus based on attacks on the four central squares.
    center = (chess.D4, chess.E4, chess.D5, chess.E5)
    for square in center:
        score += 8 * len(board.attackers(chess.WHITE, square))
        score -= 8 * len(board.attackers(chess.BLACK, square))

    # Bishop pair bonus.
    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        score += 25
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        score -= 25

    return score


def evaluate(board: chess.Board) -> int:
    """Return evaluation from the side-to-move perspective."""
    white_score = evaluate_white(board)
    return white_score if board.turn == chess.WHITE else -white_score
