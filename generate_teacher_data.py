"""Create Stockfish-supervised value targets from archived HybridChess PGNs.

Positions are encoded from the side-to-move perspective and evaluated by an
external Stockfish UCI engine. Output is kept separate from bootstrap data.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from neural_network import encode_board


DEFAULT_ENGINE = Path(
    r"C:\Users\thoma\Downloads\stockfish\stockfish-windows-x86-64-universal.exe"
)


def collect_positions(pgn_path: Path) -> list[chess.Board]:
    """Read every pre-move position from the PGN archive."""
    if not pgn_path.is_file():
        raise FileNotFoundError(f"PGN archive not found: {pgn_path}")

    positions: list[chess.Board] = []
    with pgn_path.open("r", encoding="utf-8", errors="replace") as handle:
        game_number = 0
        while game := chess.pgn.read_game(handle):
            game_number += 1
            board = game.board()
            for move in game.mainline_moves():
                if board.is_game_over(claim_draw=True):
                    break
                positions.append(board.copy(stack=False))
                board.push(move)
            if game_number % 25 == 0:
                print(f"Read {game_number} games; found {len(positions):,} positions.")

    if not positions:
        raise ValueError(f"No playable positions found in {pgn_path}")
    return positions


def choose_positions(positions: list[chess.Board], maximum: int) -> list[chess.Board]:
    """Choose evenly spaced positions to cover the archive."""
    if maximum <= 0 or len(positions) <= maximum:
        return positions
    indices = np.linspace(0, len(positions) - 1, num=maximum, dtype=np.int64)
    return [positions[int(index)] for index in np.unique(indices)]


def score_to_target(score: chess.engine.PovScore, turn: chess.Color) -> float:
    """Convert Stockfish's score to a bounded [-1, 1] side-to-move target."""
    relative = score.pov(turn)
    mate = relative.mate()
    if mate is not None:
        return 1.0 if mate > 0 else -1.0
    centipawns = relative.score()
    if centipawns is None:
        raise ValueError("Stockfish returned an evaluation without a score.")
    return float(math.tanh(centipawns / 600.0))


def append_archive(
    output_path: Path,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    append: bool,
    depth: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not append:
            raise FileExistsError(
                f"{output_path} already exists. Choose another --output path "
                "or pass --append to preserve and extend it."
            )
        with np.load(output_path) as old:
            old_x = old["positions"].astype(np.float32, copy=False)
            old_y = old["values"].astype(np.float32, copy=False)
        if old_x.ndim != 4 or old_x.shape[1:] != (18, 8, 8) or old_y.shape != (len(old_x),):
            raise ValueError(f"Existing archive has an invalid format: {output_path}")
        positions = np.concatenate((old_x, positions), axis=0)
        values = np.concatenate((old_y, values), axis=0)

    temporary = output_path.with_name(output_path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary,
        positions=positions,
        values=values,
        format_version=np.int32(2),
        teacher=np.asarray("Stockfish"),
        teacher_depth=np.int32(depth),
    )
    temporary.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate archived chess positions with Stockfish for value-network training."
    )
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE,
                        help="Path to the Stockfish executable.")
    parser.add_argument("--pgn", type=Path, default=Path("games/selfplay.pgn"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/teacher/stockfish_teacher_v1.npz"))
    parser.add_argument("--depth", type=int, default=10,
                        help="Stockfish search depth per position.")
    parser.add_argument("--max-positions", type=int, default=64,
                        help="Maximum positions to evaluate; use 0 for all positions.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hash-mb", type=int, default=512)
    parser.add_argument("--append", action="store_true",
                        help="Append to an existing teacher archive instead of replacing it.")
    args = parser.parse_args()

    if args.depth < 1 or args.max_positions < 0 or args.threads < 1 or args.hash_mb < 1:
        parser.error("depth, threads, and hash-mb must be positive; max-positions cannot be negative")
    if not args.engine.is_file():
        raise FileNotFoundError(
            f"Stockfish executable not found: {args.engine}\n"
            "Pass its location with --engine \"C:\\path\\to\\stockfish.exe\"."
        )

    all_positions = collect_positions(args.pgn)
    selected = choose_positions(all_positions, args.max_positions)
    print(f"Found {len(all_positions):,} positions; evaluating {len(selected):,} with Stockfish.")

    encoded: list[np.ndarray] = []
    targets: list[float] = []
    engine = chess.engine.SimpleEngine.popen_uci(str(args.engine))
    try:
        options = engine.options
        settings = {}
        if "Threads" in options:
            settings["Threads"] = args.threads
        if "Hash" in options:
            settings["Hash"] = args.hash_mb
        if settings:
            engine.configure(settings)

        for index, board in enumerate(selected, start=1):
            info = engine.analyse(board, chess.engine.Limit(depth=args.depth))
            score = info.get("score")
            if score is None:
                print(f"Skipping position {index}: Stockfish supplied no score.")
                continue
            encoded.append(encode_board(board).numpy())
            targets.append(score_to_target(score, board.turn))
            if index == 1 or index % 10 == 0 or index == len(selected):
                print(
                    f"Evaluated {index}/{len(selected)} "
                    f"(target {targets[-1]:+.3f}, depth {args.depth})."
                )
    finally:
        engine.quit()

    if not encoded:
        raise RuntimeError("Stockfish did not produce any usable evaluations.")

    x = np.asarray(encoded, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    append_archive(args.output, x, y, append=args.append, depth=args.depth)
    print(f"Saved {len(x):,} new Stockfish-labelled positions to {args.output}.")
    print("Targets are from the side-to-move perspective and are bounded to [-1, 1].")
    print("Train on this dataset separately with: python train.py --data-dir data/teacher")


if __name__ == "__main__":
    main()
