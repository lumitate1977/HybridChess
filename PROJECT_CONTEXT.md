# HybridChess — Project Context

Last updated: 2026-12-17
Repository: https://github.com/lumitate1977/HybridChess
Owner: lumitate1977

## Project goal

Build a strong, independently developed Python hybrid chess engine combining conventional search with a learned neural value evaluator. Improve through controlled experiments and match testing. This is separate from StockfishNN; never merge the projects unless explicitly requested.

## User decisions and environment

- Language: Python; Windows; Python 3.13.
- Hardware: Ryzen 7 5800X, Radeon RX 6600 8GB, 32GB DDR4.
- Use CPU-compatible PyTorch by default; do not assume CUDA works on the AMD GPU.
- User prefers practical step-by-step instructions and wants this context file updated at meaningful milestones.
- Preserve all checkpoints, data archives, and PGN games unless the user explicitly requests otherwise.

## Architecture

- python-chess handles legal moves and board rules.
- Custom iterative-deepening negamax with alpha-beta pruning and quiescence search.
- Handcrafted material/center/bishop-pair evaluator is the known-good baseline.
- PyTorch residual value network uses 18 planes: 12 piece planes, four castling planes, side-to-move, and en-passant.
- UCI protocol and pygame GUI are available.
- Search calls `evaluation.evaluate()` at leaf/quiescence nodes.

## Repository layout

- `engine.py`: command-line smoke test.
- `search.py`: alpha-beta search and quiescence.
- `evaluation.py`: baseline evaluation and optional neural blending.
- `neural_network.py`: 18-plane encoding and residual CNN.
- `train.py`: resumable value-network trainer; supports isolated `--models-dir`.
- `self_play.py`: baseline-engine self-play generator.
- `generate_teacher_data.py`: Stockfish-labelled position generation.
- `benchmark.py`: deterministic search smoke test.
- `uci.py`: UCI protocol with optional neural evaluator options.
- `gui.py`: pygame interface with optional neural command-line flags.
- `config.json`: initial settings.

## Data and training history

- Baseline self-play generated four 80-ply games (320 positions), all adjudicated as draws at the ply cap. These all-draw labels are weak and must not be treated as useful balanced value training. Preserve `data/selfplay_v1.npz` and `games/selfplay.pgn`.
- Stockfish executable supplied by user: `C:\Users\thoma\Downloads\stockfish\stockfish-windows-x86-64-universal.exe`.
- A 64-position Stockfish teacher test set exists at `data/teacher/stockfish_teacher_v1.npz`.
- Full teacher set exists at `data/teacher_all/stockfish_teacher_all_v1.npz`, with 320 Stockfish-labelled positions sampled from the four similar games.
- User trained a fresh model with `python train.py --data-dir data/teacher_all --models-dir models/teacher_all --epochs 5 --batch-size 32`.
- Reported MSE: epoch 1 0.055477; epoch 2 0.011818; epoch 3 0.006787; epoch 4 0.003681; epoch 5 0.003836.
- Training fit is encouraging but does not establish generalization or Elo. The 320 positions are a small, correlated dataset.

## Neural integration milestone — 2026-12-17

- Added optional neural blending in `evaluation.py`; the network is loaded lazily from the selected checkpoint and runs in CPU inference mode.
- Network predictions use the same side-to-move perspective as the search evaluator. Since teacher targets were encoded as `tanh(cp/600)`, inference approximately converts the value back to centipawns with `600 * atanh(value)` (clipped away from +/-1), then blends with handcrafted evaluation.
- Default remains handcrafted-only. Neural blending is explicitly opt-in and defaults to a conservative 15% when enabled. This is not evidence of stronger play; the small teacher set may generalize poorly.
- UCI options: `UseNeuralNetwork` (default false), `NeuralWeight` (0-100 percentage), and `NeuralCheckpoint` (default `models/teacher_all/latest.pt`).
- GUI options: `python gui.py --neural --checkpoint models/teacher_all/latest.pt --neural-weight 0.15`. Baseline launch remains `python gui.py`.
- Existing `models/latest.pt`, teacher checkpoints, datasets, and PGNs remain untouched.
- Next: user should pull, run baseline smoke test, then run neural GUI with the isolated teacher checkpoint. Check any error exactly; do not assume integration is locally verified until tested. Then compare baseline vs neural using the same positions/depth/time and color-swapped matches. Build a proper match runner and collect a larger, diverse Stockfish teacher dataset before trusting the network.

## Known limitations and next engineering work

- Current search lacks a transposition table, strong move ordering, and complete time management.
- Quiescence should be reviewed for in-check positions.
- Search strength has not yet been measured in a controlled rating match.
- The neural model is a value evaluator only; there is no policy head.
- The 320-position teacher set is too small and too correlated to establish strength.
- Future work: add search correctness tests, held-out validation, larger diverse teacher positions, match runner with color swaps and Elo confidence intervals, then search enhancements.

## Preservation rules

Never delete or overwrite model checkpoints, training data, replay archives, or PGN games unless the user explicitly asks. Keep large generated artifacts out of Git by default. Preserve the handcrafted baseline and its settings for fair A/B testing.
