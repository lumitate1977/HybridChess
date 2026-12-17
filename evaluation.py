"""Handcrafted and optional neural-network position evaluation."""
from __future__ import annotations

import math
from pathlib import Path

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 335,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Neural evaluation is deliberately opt-in. Keep the handcrafted evaluator as
# the known-good default until match testing demonstrates an improvement.
_NEURAL_ENABLED = False
_NEURAL_WEIGHT = 0.15
_NEURAL_CHECKPOINT = "models/teacher_all/latest.pt"
_NEURAL_MODEL = None
_NEURAL_LOADED_PATH: str | None = None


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

    center = (chess.D4, chess.E4, chess.D5, chess.E5)
    for square in center:
        score += 8 * len(board.attackers(chess.WHITE, square))
        score -= 8 * len(board.attackers(chess.BLACK, square))

    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        score += 25
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        score -= 25
    return score


def set_neural_evaluation(
    enabled: bool,
    checkpoint: str | None = None,
    weight: float | None = None,
) -> None:
    """Enable/disable neural blending and load the selected checkpoint lazily.

    The network predicts tanh(cp/600), so atanh approximately converts its
    output back to centipawns before blending with the handcrafted score.
    """
    global _NEURAL_ENABLED, _NEURAL_WEIGHT, _NEURAL_CHECKPOINT
    global _NEURAL_MODEL, _NEURAL_LOADED_PATH

    if checkpoint is not None:
        _NEURAL_CHECKPOINT = str(checkpoint)
    if weight is not None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("Neural weight must be between 0.0 and 1.0.")
        _NEURAL_WEIGHT = float(weight)

    if enabled:
        if _NEURAL_WEIGHT <= 0.0:
            raise ValueError("Neural weight must be greater than 0 when enabling the network.")
        checkpoint_path = str(Path(_NEURAL_CHECKPOINT))
        if _NEURAL_MODEL is None or _NEURAL_LOADED_PATH != checkpoint_path:
            if not Path(checkpoint_path).is_file():
                raise FileNotFoundError(
                    f"Neural checkpoint not found: {checkpoint_path}. "
                    "Check the path; the baseline evaluator remains available."
                )
            from neural_network import load_value_network
            _NEURAL_MODEL = load_value_network(checkpoint_path, device="cpu")
            _NEURAL_LOADED_PATH = checkpoint_path
        _NEURAL_ENABLED = True
    else:
        _NEURAL_ENABLED = False


def neural_evaluation_status() -> tuple[bool, float, str]:
    return _NEURAL_ENABLED, _NEURAL_WEIGHT, _NEURAL_CHECKPOINT


def evaluate(board: chess.Board) -> int:
    """Return an evaluation from the side-to-move perspective."""
    white_score = evaluate_white(board)
    handcrafted = white_score if board.turn == chess.WHITE else -white_score

    if not _NEURAL_ENABLED or board.is_game_over(claim_draw=True):
        return handcrafted

    import torch
    from neural_network import encode_board

    with torch.inference_mode():
        value = float(_NEURAL_MODEL(encode_board(board).unsqueeze(0)).item())
    # Avoid atanh infinities if the tanh head saturates.
    value = max(-0.999, min(0.999, value))
    neural_cp = round(600.0 * math.atanh(value))
    return round((1.0 - _NEURAL_WEIGHT) * handcrafted + _NEURAL_WEIGHT * neural_cp)
