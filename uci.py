"""Minimal UCI loop for testing with chess GUIs."""
from __future__ import annotations

import sys
import chess

from search import find_best_move


def main() -> None:
    board = chess.Board()
    depth = 4
    print("HybridChess UCI ready", flush=True)

    for raw in sys.stdin:
        command = raw.strip()
        if command == "uci":
            print("id name HybridChess 0.1.0")
            print("id author lumitate1977")
            print("uciok", flush=True)
        elif command == "isready":
            print("readyok", flush=True)
        elif command.startswith("ucinewgame"):
            board = chess.Board()
        elif command.startswith("position"):
            parts = command.split()
            try:
                if "startpos" in parts:
                    board = chess.Board()
                    move_index = parts.index("startpos") + 1
                elif "fen" in parts:
                    fen_index = parts.index("fen") + 1
                    moves_index = parts.index("moves") if "moves" in parts else len(parts)
                    board = chess.Board(" ".join(parts[fen_index:moves_index]))
                    move_index = moves_index
                else:
                    continue
                if move_index < len(parts) and parts[move_index] == "moves":
                    for uci_move in parts[move_index + 1:]:
                        board.push_uci(uci_move)
            except (ValueError, IndexError):
                continue
        elif command.startswith("go"):
            move = find_best_move(board, max_depth=depth)
            print(f"bestmove {move.uci() if move else '0000'}", flush=True)
        elif command == "stop":
            continue
        elif command == "quit":
            break


if __name__ == "__main__":
    main()
