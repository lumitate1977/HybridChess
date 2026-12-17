"""HybridChess command-line smoke test."""
import chess

from search import find_best_move


def main() -> None:
    board = chess.Board()
    print("HybridChess v0.1.0")
    print(board)
    move = find_best_move(board, max_depth=3)
    print("\nBest move:", board.san(move) if move else "(none)")
    if move:
        board.push(move)
        print(board)


if __name__ == "__main__":
    main()
