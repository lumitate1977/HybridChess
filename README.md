# HybridChess

A Python hybrid chess engine combining traditional game-tree search with a learned neural-network position evaluator.

**Current status:** initial development scaffold. The first milestone is a working legal-move engine with alpha-beta search and a transparent handcrafted evaluation. Neural evaluation and self-play training will be added incrementally and benchmarked against a fixed baseline.

## Goals

- Build our own search and evaluation pipeline.
- Use PyTorch for a neural position evaluator.
- Combine neural evaluation with alpha-beta search.
- Generate self-play games and train from game outcomes.
- Support UCI so the engine can work with compatible chess GUIs.
- Measure playing strength with repeatable matches against Stockfish and earlier versions.

## Requirements

- Python 3.11+ (Python 3.13 is the initial target)
- PyTorch
- python-chess
- NumPy

Install:

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run a quick local test:

```bat
python engine.py
```

Run the UCI engine:

```bat
python uci.py
```

## Project layout

| File | Purpose |
|---|---|
| `engine.py` | Simple command-line smoke test |
| `search.py` | Iterative-deepening alpha-beta search |
| `evaluation.py` | Handcrafted baseline evaluation |
| `neural_network.py` | PyTorch value network and board encoding |
| `train.py` | Training entry point |
| `self_play.py` | Baseline-engine self-play data generation |
| `generate_teacher_data.py` | Stockfish-supervised value-target generation from PGN archives |
| `benchmark.py` | Match/benchmark utilities |
| `uci.py` | UCI protocol loop |

## Development principles

1. Keep a known-good baseline before introducing learned components.
2. Never label an untrained network as a strength improvement.
3. Preserve model checkpoints, training data, and game archives.
4. Track engine version, search settings, color, and time controls in every benchmark.
5. Prefer reproducible tests over anecdotal games.

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the living technical plan and development log.

## Disclaimer

This is an experimental hobby chess engine, not a competitive replacement for Stockfish. Strength will be measured empirically as the project develops.

## Graphical interface

Install dependencies with `pip install -r requirements.txt`, then launch the desktop board with:

```bash
python gui.py
```

The pygame interface supports click-to-move and drag-and-drop, legal-move indicators, move highlighting, undo, restart, choosing the human side, and adjusting search depth with `+` / `-`. The engine searches on a background thread so the board remains responsive. Pawn promotions currently default to a queen. This is an initial GUI, not yet a full Chess.com feature set.

## Bootstrap self-play

Generate self-play positions with the current handcrafted search engine:

```bash
python self_play.py --games 8 --depth 2
```

This appends positions and side-to-move game-result targets to
`data/selfplay_v1.npz`, and appends PGNs to `games/selfplay.pgn`.
Games reaching the ply cap are currently labeled as draws, which can produce
poor training targets. Keep this bootstrap archive separate from teacher data.

## Stockfish teacher data

The teacher-data script reads archived games from `games/selfplay.pgn`,
evaluates selected positions with a local Stockfish executable, and saves
side-to-move value targets separately at
`data/teacher/stockfish_teacher_v1.npz`. It does not modify the original
self-play NPZ or PGN.

On the configured Windows machine, the default executable path is:

```text
C:\Users\thoma\Downloads\stockfish\stockfish-windows-x86-64-universal.exe
```

Generate a small first batch (64 positions at depth 10 by default):

```bash
python generate_teacher_data.py
```

To evaluate every position in the PGN archive, use `--max-positions 0`.
To choose another executable, pass `--engine "C:\path\to\stockfish.exe"`.
The script refuses to overwrite an existing teacher archive unless
`--append` is supplied. Use a different `--output` path for a separate run.

Train only on the Stockfish-labelled dataset:

```bash
python train.py --data-dir data/teacher --epochs 5 --batch-size 64
```

The trainer's data directory is deliberate: pointing it at `data` would
also load the weak capped-draw bootstrap archive. The resulting checkpoint
is still not connected to search; validate it before integrating it.
