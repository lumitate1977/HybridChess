"""Iterative-deepening negamax search with alpha-beta pruning."""
from __future__ import annotations

import time
import chess

from evaluation import evaluate

MATE_SCORE = 100_000


def move_order_score(board: chess.Board, move: chess.Move) -> int:
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        victim_value = 10 if victim is None else {
            chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10,
        }[victim.piece_type]
        attacker_value = 0 if attacker is None else {
            chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10,
        }[attacker.piece_type]
        return 10_000 + victim_value * 10 - attacker_value
    if move.promotion:
        return 9_000
    return 0


def quiescence(board: chess.Board, alpha: int, beta: int, remaining: int) -> int:
    if board.is_checkmate():
        return -MATE_SCORE
    if board.is_game_over(claim_draw=True):
        return 0

    stand_pat = evaluate(board)
    if remaining <= 0:
        return stand_pat
    if stand_pat >= beta:
        return beta
    alpha = max(alpha, stand_pat)

    captures = sorted(
        (m for m in board.legal_moves if board.is_capture(m) or m.promotion),
        key=lambda m: move_order_score(board, m),
        reverse=True,
    )
    for move in captures:
        board.push(move)
        score = -quiescence(board, -beta, -alpha, remaining - 1)
        board.pop()
        if score >= beta:
            return beta
        alpha = max(alpha, score)
    return alpha


def negamax(board: chess.Board, depth: int, alpha: int, beta: int,
            ply: int = 0, qdepth: int = 8) -> tuple[int, chess.Move | None]:
    if board.is_checkmate():
        return -MATE_SCORE + ply, None
    if board.is_game_over(claim_draw=True):
        return 0, None
    if depth <= 0:
        return quiescence(board, alpha, beta, qdepth), None

    best_move = None
    best_score = -MATE_SCORE
    moves = sorted(board.legal_moves,
                   key=lambda m: move_order_score(board, m), reverse=True)
    for move in moves:
        board.push(move)
        score, _ = negamax(board, depth - 1, -beta, -alpha, ply + 1, qdepth)
        score = -score
        board.pop()

        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best_score, best_move


def find_best_move(board: chess.Board, max_depth: int = 4,
                   time_limit: float | None = None) -> chess.Move | None:
    """Return the best move found; keep the last completed iteration."""
    if board.is_game_over(claim_draw=True):
        return None

    start = time.monotonic()
    best_move = next(iter(board.legal_moves), None)
    for depth in range(1, max_depth + 1):
        if time_limit is not None and time.monotonic() - start >= time_limit:
            break
        _, candidate = negamax(board, depth, -MATE_SCORE, MATE_SCORE)
        if candidate is not None:
            best_move = candidate
        if time_limit is not None and time.monotonic() - start >= time_limit:
            break
    return best_move
