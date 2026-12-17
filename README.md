# HybridChess

A Python hybrid chess engine combining traditional game-tree search with a learned neural-network position evaluator.

**Current status:** experimental engine with a working handcrafted search baseline and an optional PyTorch value network. Neural evaluation remains opt-in and must be match-tested against the baseline.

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
- pygame (desktop GUI)

Install:

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the baseline engine:

```bat
python engine.py
python gui.py
python uci.py
```

Run the GUI with the trained teacher checkpoint:

```bat
python gui.py --neural --checkpoint models/teacher_all/latest.pt --neural-weight 0.15
```

The default remains the handcrafted baseline. The neural evaluator loads the checkpoint only when explicitly enabled. Its output is converted back from the training target scale (tanh(cp/600)) and blended with the handcrafted score. Start with a small blend (15%); this is an experiment, not a proven strength improvement.

For UCI, send these commands after the engine's `uci` handshake:

```text
setoption name NeuralCheckpoint value models/teacher_all/latest.pt
setoption name NeuralWeight value 15
setoption name UseNeuralNetwork value true
```

Set `UseNeuralNetwork` to false to return to the baseline. `NeuralWeight` is a percentage from 0 to 100.

## Project layout

| File | Purpose |
|---|---|
| `engine.py` | Simple command-line smoke test |
| `search.py` | Iterative-deepening alpha-beta search |
| `evaluation.py` | Handcrafted baseline and optional neural blending |
| `neural_network.py` | Board encoding and value network |
| `train.py` | Training entry point |
| `self_play.py` | Baseline-engine self-play data generation |
| `generate_teacher_data.py` | Stockfish-supervised value-target generation |
| `benchmark.py` | Search benchmark |
| `uci.py` | UCI protocol loop |
| `gui.py` | Pygame desktop interface |

## Development principles

1. Keep a known-good baseline before introducing learned components.
2. Never label an untrained network as a strength improvement.
3. Preserve model checkpoints, training data, and game archives.
4. Track engine version, search settings, color, and time controls in every benchmark.
5. Prefer reproducible tests over anecdotal games.

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the living technical plan and development log.

## Stockfish teacher data

The teacher-data script reads archived games from `games/selfplay.pgn`, evaluates positions with a local Stockfish executable, and saves side-to-move value targets separately under `data/teacher`. It does not modify the original self-play NPZ or PGN.

On the configured Windows machine, the default executable path is:

```text
C:\Users\thoma\Downloads\stockfish\stockfish-windows-x86-64-universal.exe
```

Generate the full teacher archive:

```bat
python generate_teacher_data.py --max-positions 0 --output data/teacher_all/stockfish_teacher_all_v1.npz
```

Train in an isolated checkpoint directory:

```bat
python train.py --data-dir data/teacher_all --models-dir models/teacher_all --epochs 5 --batch-size 32
```

The current teacher set contains 320 positions from four similar games. Low training MSE is not an Elo measurement; collect diverse positions and use held-out validation before drawing conclusions.

## Preservation

Do not delete existing checkpoints, training archives, or PGN games. Keep generated artifacts out of Git unless explicitly requested.
