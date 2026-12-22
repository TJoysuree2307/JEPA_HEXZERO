# JEPA_HEXZERO

JEPA_HEXZERO is an AlphaZero-style agent for 11×11 Hex. During training, two auxiliary predictors use recorded moves to predict features of future boards. The predictor at block 5 predicts a spatial feature map two plies ahead. The predictor at block 10 predicts a pooled board representation six plies ahead. During play, the policy and value heads guide Monte Carlo tree search (MCTS) over legal board positions.

Chun Yin Lam developed the original HexZero agent. Tanuj Joysuree designed and implemented the two JEPA predictors and integrated them into HexZero’s training.

## Run a match

Use Python 3.10 or newer. Install the dependencies in your Python environment, then run an 11×11 game from the repo root.

```bash
python -m pip install -r requirements.txt
python Hex.py
```

The local engine runs original HexZero as Red and the benchmarked JEPA agent as Blue in the same process. Red connects top to bottom, Blue connects left to right, and Blue can swap on its first turn.

## Checkpoints

Both checkpoints use the same HexZero policy/value network and MCTS at play time.

| Agent          | Weights in `agents/HexZero` | Training                                                     |
| -------------- | --------------------------- | ------------------------------------------------------------ |
| `HexZeroAgent` | `hex11_100k.pt`             | Original HexZero                                             |
| `JEPAAgent`    | `jepa_epoch4.pt`            | Block 5 predicts two plies and the final trunk predicts six. |

The JEPA checkpoint was fine-tuned on 256-visit teacher targets. The auxiliary predictors are used during training. The checkpoints store the encoder and policy/value heads used by the game runner.

## Train the models

Edit `ExperimentConfig` near the top of [experiments/hexzero_jepa.py](experiments/hexzero_jepa.py), then run the experiment from the repo root.

```bash
python -m experiments.hexzero_jepa
```

The default output directory is `runs/hexzero_jepa`. Set `resume=True` with the same settings to continue a run, or change `output` to start a new run with different settings.

# HEXZERO arch

Architecture (~3.13M parameters at 10 blocks x 128 channels, ~6.3 MB in BF16):

- Input: Canonical border-padded tensor [B, 3, N+2, N+2]
  Plane 0: current player stones + Top/Bottom borders
  Plane 1: opponent stones + Left/Right borders
  Plane 2: valid N\*N interior mask (0 on frame, 1 on interior)
- Stem: Conv3x3(3 -> C, pad=1, bias=False)
- Trunk: Alternating Standard Pre-Act ResBlocks (blocks 1,3,5,7,9) and
  Global-Pool FiLM Pre-Act ResBlocks (blocks 2,4,6,8,10) with
  Interior-Masked Mean(÷N²) + Max pooling for exact 7x7 -> 9x9 -> 11x11 transfer
- Trunk Exit: BN(C) -> ReLU
- Policy Head: Conv1x1(C->32) -> BN -> ReLU (+ Global Pool Bias) -> Conv1x1(32->1)
  -> crop interior [1:-1, 1:-1] -> flatten [B, N*N] -> mask occupied
- Value Head: Conv1x1(C->32) -> BN -> ReLU -> Interior-Masked Mean+Max(64)
  -> FC(64->64) -> ReLU -> FC(64->1) -> tanh in [-1, +1]
- Aux Win-Chain Head (for training only; skipped when return_aux=False):
  Conv1x1(C->1) -> crop interior [1:-1, 1:-1] -> [B, N, N] logits
