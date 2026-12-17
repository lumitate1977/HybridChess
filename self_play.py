"""Self-play game generation scaffold."""
import chess


def play_random_smoke_game(max_plies: int = 80) -> chess.Board:
    """Play a random legal game for pipeline smoke tests only."""
    import random

    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        board.push(random.choice(list(board.legal_moves)))
    return board


def main() -> None:
    board = play_random_smoke_game()
    print("Smoke-test game finished:", board.result(claim_draw=True))
    print("This is random-play validation, not training-quality self-play.")


if __name__ == "__main__":
    main()
