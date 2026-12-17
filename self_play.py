"""Generate self-play games and value targets for the HybridChess network.

This is bootstrap training data from the current handcrafted search engine,
not a strong external-teacher dataset. Ply-capped games are labeled as draws.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from neural_network import encode_board
from search import find_best_move


def play_game(depth: int, max_plies: int):
    board = chess.Board()
    positions: list[np.ndarray] = []
    game = chess.pgn.Game()
    node = game
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        positions.append(encode_board(board).numpy())
        move = find_best_move(board, max_depth=depth)
        if move is None or move not in board.legal_moves:
            break
        board.push(move)
        node = node.add_variation(move)

    capped = not board.is_game_over(claim_draw=True)
    result = "1/2-1/2" if capped else board.result(claim_draw=True)
    game.headers["Event"] = "HybridChess Bootstrap Self-Play"
    game.headers["White"] = f"HybridChess depth {depth}"
    game.headers["Black"] = f"HybridChess depth {depth}"
    game.headers["Result"] = result
    game.headers["PlyCapAdjudicatedDraw"] = str(capped)

    white_value = 1.0 if result == "1-0" else -1.0 if result == "0-1" else 0.0
    targets = np.asarray(
        [white_value if ply % 2 == 0 else -white_value for ply in range(len(positions))],
        dtype=np.float32,
    )
    return np.asarray(positions, dtype=np.float32), targets, game, result


def append_dataset(path: Path, new_x: np.ndarray, new_y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path) as old:
            x = np.concatenate((old["positions"], new_x), axis=0)
            y = np.concatenate((old["values"], new_y), axis=0)
    else:
        x, y = new_x, new_y
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, positions=x, values=y, format_version=np.int32(1))
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HybridChess self-play training data.")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--data", type=Path, default=Path("data/selfplay_v1.npz"))
    parser.add_argument("--pgn", type=Path, default=Path("games/selfplay.pgn"))
    args = parser.parse_args()
    if args.games < 1 or args.depth < 1 or args.max_plies < 2:
        parser.error("games/depth must be positive and max-plies must be at least 2")

    total = 0
    args.pgn.parent.mkdir(parents=True, exist_ok=True)
    with args.pgn.open("a", encoding="utf-8") as pgn_file:
        for i in range(args.games):
            x, y, game, result = play_game(args.depth, args.max_plies)
            if len(x):
                append_dataset(args.data, x, y)
                total += len(x)
            exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
            pgn_file.write(game.accept(exporter) + "\n\n")
            print(f"Game {i + 1}/{args.games}: {result}, {len(x)} positions")
    print(f"Saved {total} positions to {args.data}")
    print(f"PGN archive: {args.pgn}")


if __name__ == "__main__":
    main()
