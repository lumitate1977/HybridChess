"""Small deterministic search benchmark."""
import time
import chess

from search import find_best_move


def main() -> None:
    board = chess.Board()
    start = time.perf_counter()
    move = find_best_move(board, max_depth=3)
    elapsed = time.perf_counter() - start
    print(f"Position: starting position")
    print(f"Depth: 3")
    print(f"Best move: {move}")
    print(f"Elapsed: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
