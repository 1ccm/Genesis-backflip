# Go2 Backflip (Isaac Lab)

High-fidelity reinforcement learning tasks, configs, and scripts to train a
Unitree Go2 to execute a standing backflip inside Isaac Lab / Isaac Sim using
RSL-RL.

## Highlights

- Custom manager-based task (`Template-Go2backflip-v0`) with tailored
  observations, events, and rewards for the flip sequence.
- Drop-in PPO configuration for RSL-RL plus headless train/play entry points.
- Built-in video capture pipeline and helper Makefile for day-to-day workflows.
- Documented asset layout so large USD files stay out of git yet are easy to
  reproduce locally.

## Requirements

- Isaac Sim 5.1 / Isaac Lab 3.x with the `isaaclab.sh` launcher available.
- Python environment where Isaac Lab is installed (conda/uv recommended).
- GPU with CUDA support for training many parallel environments.

Install the extension in editable mode once per environment:

```bash
$ISAACLAB_BIN -p python -m pip install -e source/go2backflip
```

## Quick start

1. **Prepare assets** – follow [`docs/ASSETS.md`](docs/ASSETS.md) and copy the
   Unitree Go2 USD into `source/go2backflip/data/robot/Unitree/Go2`.
2. **List available tasks** – `python scripts/list_envs.py | grep Go2backflip`.
3. **Sanity check** – `make zero-agent` boots the env with a dummy policy.
4. **Train PPO** –

   ```bash
   make train NUM_ENVS=4096 MAX_ITERS=10000 RUN_NAME=baseline EXTRA="--seed 1"
   ```

   Checkpoints land under `logs/rsl_rl/go2backflip/<timestamp>/`.
5. **Evaluate a checkpoint** –

   ```bash
   make play CHECKPOINT=/abs/path/to/model_1999.pt PLAY_ENVS=1 EXTRA="--headless"
   ```

6. **Record a video** –

   ```bash
   make video CHECKPOINT=/abs/path/to/model_1999.pt VIDEO_LENGTH=500
   ```

`make help` prints every supported target plus optional knobs.

## Repository layout

```
.
├── Makefile                         # common workflows (train/play/video/clean)
├── README.md                        # this file
├── docs/
│   ├── ASSETS.md                    # how to copy non-tracked USD assets
│   └── RELEASE_CHECKLIST.md         # checklist before pushing a release
├── scripts/
│   └── rsl_rl/{train,play}.py       # Isaac Lab entry points (unchanged)
├── source/go2backflip/
│   ├── go2backflip/tasks/...        # task cfgs, rewards, reset logic
│   ├── go2backflip/assets/unitree.py# Unitree Go2 articulation config
│   └── data/robot/Unitree/Go2/      # placeholder for go2.usd (see docs)
└── logs/, outputs/                  # ignored training artifacts
```

## Asset preparation

Large USD files are ignored by git.  Populate
`source/go2backflip/data/robot/Unitree/Go2/go2.usd` with the Go2 asset shipped
with Isaac Sim (or convert the official URDF) before running any simulation.
`docs/ASSETS.md` walks through the process and includes a verification snippet.

## Logs & outputs

`logs/`, `outputs/`, `videos/`, and similar folders stay git-ignored.  Use
`make clean-artifacts` to remove them before pushing to GitHub or when creating
release artifacts.

## Release checklist

`docs/RELEASE_CHECKLIST.md` enumerates the steps we follow before publishing a
build (asset sync, linting, smoke tests, video capture, etc.).  Keep it updated
when processes evolve.

## Contributing

Run `pre-commit run --all-files` (optional but recommended) before opening a PR.
Contributions should include documentation updates whenever tasks, assets, or
interfaces change.
