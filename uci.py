"""Minimal UCI loop with optional neural evaluation."""
from __future__ import annotations

import sys
import chess

from evaluation import set_neural_evaluation, neural_evaluation_status
from search import find_best_move


def main() -> None:
    board = chess.Board()
    depth = 4
    neural_enabled, neural_weight, neural_checkpoint = neural_evaluation_status()
    print("HybridChess UCI ready", flush=True)

    for raw in sys.stdin:
        command = raw.strip()
        if command == "uci":
            print("id name HybridChess 0.2.0")
            print("id author lumitate1977")
            print('option name UseNeuralNetwork type check default false')
            print(f'option name NeuralWeight type spin default {neural_weight:.2f} min 0 max 100')
            print(f'option name NeuralCheckpoint type string default {neural_checkpoint}')
            print("uciok", flush=True)
        elif command == "isready":
            print("readyok", flush=True)
        elif command.startswith("setoption name "):
            setting = command[len("setoption name "):]
            name, sep, value = setting.partition(" value ")
            name = name.strip()
            value = value.strip()
            try:
                if name == "UseNeuralNetwork":
                    enabled = value.lower() in ("true", "1", "yes")
                    set_neural_evaluation(enabled, neural_checkpoint, neural_weight)
                    neural_enabled = enabled
                    print(f"info string neural evaluation {'enabled' if enabled else 'disabled'}", flush=True)
                elif name == "NeuralWeight":
                    neural_weight = float(value) / 100.0
                    set_neural_evaluation(neural_enabled, neural_checkpoint, neural_weight)
                    print(f"info string neural blend weight {neural_weight:.2f}", flush=True)
                elif name == "NeuralCheckpoint":
                    neural_checkpoint = value
                    set_neural_evaluation(neural_enabled, neural_checkpoint, neural_weight)
                    print(f"info string neural checkpoint set to {neural_checkpoint}", flush=True)
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                neural_enabled = False
                set_neural_evaluation(False, neural_checkpoint, neural_weight)
                print(f"info string neural option error: {exc}", flush=True)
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
