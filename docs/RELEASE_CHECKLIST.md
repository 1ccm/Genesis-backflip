# Release Checklist

Use the list below before publishing a new GitHub release or sharing the
repository internally.

1. **Sync with Isaac Lab** – make sure the targeted Isaac Lab / Isaac Sim
   version is installed and mention it in the release notes if it changed.
2. **Install the extension** – run `python -m pip install -e source/go2backflip`
   from the Isaac Lab interpreter to ensure setup.py still works.
3. **Populate assets** – follow `docs/ASSETS.md` and confirm that
   `source/go2backflip/data/robot/Unitree/Go2/go2.usd` exists locally.
4. **Clean artifacts** – `make clean-artifacts` to drop huge `logs/` or
   `outputs/` directories before pushing.
5. **Lint & quick sim** – run `pre-commit run --all-files` (if configured) and
   `make zero-agent` to confirm the environment still boots headless.
6. **Train smoke test** – run a short training job, e.g.

   ```bash
   make train NUM_ENVS=128 MAX_ITERS=5 RUN_NAME=smoke
   ```

   Verify that a checkpoint appears under `logs/rsl_rl/go2backflip/`.
7. **Record evidence** – `make video CHECKPOINT=<path>` to regenerate a short
   clip that can be attached to the release or PR summary.
8. **Update documentation** – refresh `README.md` with highlights, metrics, or
   links to new demos if anything changed.
9. **Final git check** – ensure `git status` is clean except for files you want
   to ship, then push to GitHub.

Keeping this list in the repo makes it easier for the team (and reviewers) to
see the bar the project was validated against.
