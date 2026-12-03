# DiSPO flow matching and coverage-weighted training

Conditional outcome and action generators trained with flow matching, using the DiSPO Bellman target, conditional U-Net architecture, outcome scaling, EMA inference, and elite outcome selection. Coverage uses the state and Bellman outcome to weight or select examples for the action readout. Both methods collect with random outcome draws. The implementation supports discrete and bounded continuous actions, accumulating uniform transition replay, full checkpoint resume, and fresh outcome/action generation during evaluation.

See [implementation and commands](shared_readout/dispo_fm/README.md).

## GPU setup

```bash
conda env create -f environment.yml
conda activate dispo-fm-gpu
wandb login
python shared_readout/run.py train --device cuda --output shared_readout/fm_v3_results/coverage --method coverage --rounds 100
```

The Conda environment pins Python 3.11 and PyTorch 2.14.1 with CUDA 12.6 wheels. Training and evaluation default to `--device auto`, which uses CUDA when available and otherwise runs on CPU. Use `--device cuda` to require a GPU or `--device cuda:0` to select a specific GPU.

Garnet training runs evaluation every five rounds and at the final round. The trainer prints the results and saves them under `evaluation/roundNNN/` inside the run directory. Set `--eval-every N` to change the interval or `--eval-every 0` to disable automatic evaluation.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest shared_readout.dispo_fm.test_core -v
```

## OGBench AntMaze

See [OGBench AntMaze setup](shared_readout/dispo_fm/README.md#ogbench-antmaze) to train and evaluate DiSPO-FM on the Medium `navigate`, `stitch`, and `explore` datasets.

## MiniGrid Playground

To try MiniGrid Playground, install `minigrid==3.3.0` in the training environment and run:

```bash
python shared_readout/run.py train --environment playground --method uniform \
  --device cuda --seed 0 --output shared_readout/fm_v3_results/playground_uniform_seed0
```

For coverage, change the method and output path. Both methods collect experience without task rewards. `--seed` fixes the layout and starting state, and `--train-seed` changes the training RNG independently. Every evaluation reports room visit, ball pickup, and ball delivery success (10 episodes per task by default). The outcome features combine DiSPO Fourier features with agent room, ball room, and ball possession indicators.

## Reference

Chuning Zhu et al., *Distributional Successor Features Enable Zero-Shot Policy Optimization*, NeurIPS 2024. Official repository: https://github.com/WEIRDLabUW/dispo

The `dispo_official` directory contains retrieved reference source from commit `03abef45836b1c238ff90b5b8e93132d3dc41e91`. The PyTorch flow-matching implementation is in `shared_readout/dispo_fm`. Its architecture, training choices, and FM-specific adaptations are documented there.
