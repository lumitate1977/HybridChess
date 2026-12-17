# HybridChess — Project Context

Last updated: 2026-12-17
Repository: https://github.com/lumitate1977/HybridChess
Owner: lumitate1977

## Project goal

Build a strong, independently developed Python hybrid chess engine. The design combines a conventional search engine (negamax, alpha-beta, iterative deepening and later transposition tables) with a PyTorch neural network that evaluates chess positions. Improve it through measured experiments and self-play.

This is a separate project from the user's existing StockfishNN project. Do not modify or merge the two projects unless explicitly requested.

## User decisions

- Approach: hybrid (traditional search + neural network).
- Language: Python.
- Primary goal: make the strongest engine realistically achievable.
- Hardware: Windows desktop, AMD Ryzen 7 5800X, Radeon RX 6600 8GB, 32GB DDR4 RAM.
- PyTorch CUDA is not assumed available on this AMD GPU. Start with CPU-compatible code; investigate supported AMD acceleration separately without blocking development.
- User prefers practical, step-by-step development and wants this file updated when meaningful project decisions or milestones change.

## Initial architecture

- Board rules and legal move generation: python-chess.
- Search: custom iterative-deepening negamax with alpha-beta pruning.
- Baseline evaluation: handcrafted material and simple positional terms.
- Neural evaluator: PyTorch residual convolutional value network.
- Board input: 18 planes (12 piece planes, 4 castling-right planes, side-to-move plane, en-passant plane).
- Training: future self-play/game-outcome data pipeline.
- Interface: minimal UCI loop.
- Data: NumPy archives / PGN.
- Benchmarks: repeatable matches with color swaps and fixed time controls.

## Repository layout

- `engine.py`: command-line smoke test.
- `search.py`: alpha-beta search and quiescence.
- `evaluation.py`: handcrafted baseline evaluation.
- `neural_network.py`: board encoding and value network.
- `train.py`: resumable PyTorch value-network trainer for the version-1 self-play dataset.
- `self_play.py`: baseline-engine self-play generator; creates persistent position/outcome NPZ data and PGN archives.
- `benchmark.py`: deterministic search smoke test.
- `uci.py`: minimal UCI protocol.
- `gui.py`: pygame desktop board connected to the custom search engine.
- `config.json`: initial settings.
- `models/`, `data/`, `games/`, `logs/`: local artifact directories; large generated artifacts are git-ignored.

## Graphical interface milestone

- Added `gui.py`, a pygame desktop board using `python-chess` for all legal move validation.
- Supports click-to-move, drag-and-drop, legal destination markers, last-engine-move highlighting, undo, restart, side selection, and adjustable search depth.
- Engine search runs in a background thread to keep the UI responsive.
- Promotions currently default to queen; a dedicated promotion chooser is a follow-up improvement.
- Added `pygame` to `requirements.txt`.
- GUI has been committed but has not yet been run on the user's Windows machine. Treat it as unverified until the user launches it and shares any errors.

## Current status — v0.1.0 scaffold

The initial repository has a runnable handcrafted baseline search and minimal UCI support. The neural network and training/self-play modules are scaffolds; the network is not trained and is not yet connected to search. Do not claim neural strength or self-play learning is implemented until it is tested and integrated.

## Immediate next steps

1. Install dependencies on Windows and run `python gui.py`; fix any runtime issues from the first launch.
2. Add a dedicated promotion chooser, move list, evaluation display, and analysis controls to the GUI.
3. Add search correctness tests (mate finding, stalemate, legal move return, terminal positions), including the quiescence-in-check fix.
4. Add transposition table, principal-variation move ordering, killer/history heuristics, and robust time management.
5. Add a validated neural inference wrapper and connect it as an optional evaluator.
6. Define a versioned self-play dataset format and training targets.
7. Add reproducible match testing against Stockfish with color swaps, fixed time controls, PGN output, and Elo confidence intervals.

## Preservation rules

- Never delete model checkpoints, replay/training data, or archived games unless the user explicitly asks.
- Keep generated large artifacts out of Git by default; document backup/export practices before cleanup.
- Preserve a known-good baseline and benchmark results before changing search or evaluation.
- Update this file after meaningful architectural, configuration, or benchmark changes.

## Initial training pipeline milestone

- Replaced random-play smoke testing with baseline-search self-play generation in `self_play.py`.
- Position tensors use the existing 18-plane board encoding. Targets are final game outcomes from the side-to-move perspective.
- Dataset is appended to `data/selfplay_v1.npz`; games are appended to `games/selfplay.pgn`.
- Games reaching the configured ply cap are labeled as draws. This is an approximation and can introduce noisy targets.
- Replaced the `train.py` placeholder with a CPU-compatible PyTorch trainer using MSE value loss, gradient clipping, and AdamW.
- Checkpoints save to `models/latest.pt` and numbered `models/cycle_XXXX.pt`; `--resume` restores model and optimizer state.
- This is bootstrap self-play from the current handcrafted engine, not Stockfish-supervised or high-strength training.
- The trained checkpoint is not yet connected to search. It must be evaluated before enabling it.
- User must run the scripts locally; no self-play or model training has been executed on the user's computer yet.


## Stockfish teacher-data pipeline — 2026-12-17

- User confirmed Stockfish is installed and supplied this executable path: `C:\Users\thoma\Downloads\stockfish\stockfish-windows-x86-64-universal.exe`.
- Added `generate_teacher_data.py`. It reads the existing `games/selfplay.pgn`, selects evenly spaced positions (64 by default), evaluates each with Stockfish UCI at depth 10 by default, and encodes the resulting score from the side-to-move perspective.
- Centipawn evaluations are mapped to [-1, 1] with `tanh(cp / 600)`; mate scores map to +/-1.
- Output defaults to `data/teacher/stockfish_teacher_v1.npz`, separate from and non-destructive to `data/selfplay_v1.npz` and `games/selfplay.pgn`.
- Existing output is not overwritten unless `--append` is explicitly passed. The default sample is 64 positions; `--max-positions 0` evaluates all positions.
- Training should use `python train.py --data-dir data/teacher --epochs 5 --batch-size 64` so the weak all-draw bootstrap archive in the parent `data` directory is excluded.
- User's supplied executable is configured as the default path in the script. It can be overridden with `--engine`.
- README documents the teacher workflow. This is implemented in GitHub but has not yet been run on the user's PC. Next: pull, run the script, and share the complete output or traceback. Do not start training until the teacher archive is successfully created and inspected.


## First Stockfish teacher batch verified — 2026-12-17

- User ran `generate_teacher_data.py` successfully using the configured local Stockfish executable.
- The script read 320 archived positions and evaluated 64 evenly spaced positions at Stockfish depth 10.
- All 64 evaluations completed and were saved to `data/teacher/stockfish_teacher_v1.npz`.
- Reported sample targets ranged from approximately -0.262 to +0.508; all were bounded and expressed from the side-to-move perspective.
- This confirms Stockfish UCI startup, analysis, score conversion, board encoding, and teacher archive writing on the user's Windows PC.
- Do not train on only 64 samples as a serious model; use all 320 archived positions for a more useful initial experiment. To keep the existing 64-sample archive untouched, create a separate all-position archive under a separate data directory, e.g. `python generate_teacher_data.py --max-positions 0 --output data/teacher_all/stockfish_teacher_all_v1.npz`.
- Then train only from that directory with `python train.py --data-dir data/teacher_all --epochs 5 --batch-size 32`. This avoids mixing in the weak all-draw bootstrap dataset or duplicating the existing 64-sample archive.
- The dataset is still small and comes from only four similar baseline self-play games; treat training as a pipeline smoke test, not a meaningful strength improvement. The trained network remains disconnected from search.

## Training commands

```bash
python self_play.py --games 8 --depth 2
python train.py --epochs 5 --batch-size 64
python train.py --resume --epochs 5
```

## Latest bug fix — board encoding / self-play startup

- User ran the initial self-play command and hit an `AttributeError` in `neural_network.py`: this python-chess version does not expose `chess.KING_SIDE` or `chess.QUEEN_SIDE` module constants.
- Fixed castling-plane encoding to call `board.has_kingside_castling_rights(color)` and `board.has_queenside_castling_rights(color)` directly. The four castling planes remain ordered White kingside, White queenside, Black kingside, Black queenside.
- GitHub commit: `ad4599c0cfadcab3687939e89c53d877c132ca35`.
- This is a source-level fix; it has not yet been run on the user's Windows machine. The self-play batch and training have therefore not been confirmed successful.
- Next verification: pull the commit, rerun the small self-play batch, and share the complete output or next traceback. Do not start training until self-play creates or appends the dataset successfully.

## Latest local self-play run — 2026-12-17

- After the castling-constant fix, the user's self-play process progressed beyond board encoding and completed at least the first three games.
- Reported output so far:
  - Game 1/4: draw, 80 positions.
  - Game 2/4: draw, 80 positions.
  - Game 3/4: draw, 80 positions.
- The command used the configured 80-ply cap. Since capped unfinished games are currently adjudicated as draws, these games produce draw labels for all saved positions. This is a weak/noisy training signal and should not be used as the first training batch without review.
- Game 4 output has not yet been reported. The run demonstrates that the previous chess.KING_SIDE startup error is no longer blocking execution, but the complete batch and dataset write are not yet confirmed.
- Next engineering task: improve self-play targets before training. Prefer a teacher evaluation at each saved position (e.g. Stockfish, if available) or a carefully designed adjudication scheme; simply labeling every position from a ply-capped game as a draw risks teaching the value network to predict draws indiscriminately.
- Do not delete or overwrite any existing self-play archive, PGN, or checkpoints while changing this pipeline.

## First complete self-play batch — 2026-12-17

- User confirmed the first 4-game self-play command completed successfully after the board-encoding fix.
- Results: all four games reached the 80-ply cap and were recorded as draws; each game contributed 80 positions.
- Dataset successfully saved/appended at `data/selfplay_v1.npz`: 320 positions.
- PGN archive successfully saved/appended at `games/selfplay.pgn`.
- This verifies the current self-play data-generation and archive-write path on the user's Windows machine.
- Important data-quality warning: all 320 positions currently receive draw outcomes because all four games were capped before a natural terminal result. Do not treat this as useful balanced value-training data; avoid starting the trainer on this batch alone.
- Preserve both generated files. Do not reset or overwrite the archive.
- Next task before training: improve target generation. Check whether Stockfish is available as an external teacher; if not, implement a less misleading capped-game target strategy and/or let games continue longer with a principled adjudication method. A teacher-evaluation target is preferred over labeling every capped position as a draw.
