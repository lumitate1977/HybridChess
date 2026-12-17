"""Neural position evaluator scaffold.

The network predicts a scalar value in [-1, 1] from the side-to-move
perspective. It is not trained initially; search should use the handcrafted
baseline until a validated checkpoint exists.
"""
from __future__ import annotations

import chess
import torch
from torch import nn


def encode_board(board: chess.Board) -> torch.Tensor:
    """Encode a board as [18, 8, 8] float32 planes."""
    planes = torch.zeros((18, 8, 8), dtype=torch.float32)
    piece_plane = {
        (chess.WHITE, chess.PAWN): 0, (chess.WHITE, chess.KNIGHT): 1,
        (chess.WHITE, chess.BISHOP): 2, (chess.WHITE, chess.ROOK): 3,
        (chess.WHITE, chess.QUEEN): 4, (chess.WHITE, chess.KING): 5,
        (chess.BLACK, chess.PAWN): 6, (chess.BLACK, chess.KNIGHT): 7,
        (chess.BLACK, chess.BISHOP): 8, (chess.BLACK, chess.ROOK): 9,
        (chess.BLACK, chess.QUEEN): 10, (chess.BLACK, chess.KING): 11,
    }
    for square, piece in board.piece_map().items():
        rank, file = chess.square_rank(square), chess.square_file(square)
        planes[piece_plane[(piece.color, piece.piece_type)], rank, file] = 1.0

    for index, color in enumerate((chess.WHITE, chess.BLACK)):
        for wing in (chess.KING_SIDE, chess.QUEEN_SIDE):
            plane = 12 + index * 2 + (0 if wing == chess.KING_SIDE else 1)
            if board.has_castling_rights(color) and board.has_kingside_castling_rights(color) == (wing == chess.KING_SIDE):
                # Rights are encoded per color/wing below for clarity.
                pass
            allowed = (board.has_kingside_castling_rights(color) if wing == chess.KING_SIDE
                       else board.has_queenside_castling_rights(color))
            if allowed:
                planes[plane].fill_(1.0)

    if board.turn == chess.WHITE:
        planes[16].fill_(1.0)
    if board.ep_square is not None:
        planes[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0
    return planes


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.layers(x))


class ChessValueNetwork(nn.Module):
    def __init__(self, channels: int = 64, residual_blocks: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(18, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.residual = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(residual_blocks))
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 8, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.residual(self.stem(x))).squeeze(-1)


def load_value_network(path: str, device: str = "cpu") -> ChessValueNetwork:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ChessValueNetwork(
        channels=checkpoint.get("channels", 64),
        residual_blocks=checkpoint.get("residual_blocks", 4),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model
