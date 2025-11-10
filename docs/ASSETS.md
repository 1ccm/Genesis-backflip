# Simulation Assets

The repository keeps the directory structure that Isaac Lab expects, but the
heavy USD/mesh assets are intentionally **not** tracked so the project can stay
lightweight.  To run the environments you must provide the assets locally.

## Unitree Go2

The custom environment references `source/go2backflip/data/robot/Unitree/Go2`
and expects the following content:

```
source/go2backflip/data/robot/Unitree/Go2/
├── go2.usd
└── go2_description/  # optional meshes/textures that ship with the USD
```

Steps to populate the directory:

1. **From Isaac Lab install** – copy the Unitree Go2 USD that ships with Isaac
   Sim/Isaac Lab.  Example:

   ```bash
   export ISAACLAB_ROOT=/path/to/IsaacLab
   mkdir -p source/go2backflip/data/robot/Unitree/Go2
   cp "${ISAACLAB_ROOT}/source/isaac_assets/Robots/Unitree/Go2/go2.usd" \
      source/go2backflip/data/robot/Unitree/Go2/go2.usd
   cp -r "${ISAACLAB_ROOT}/source/isaac_assets/Robots/Unitree/Go2/go2_description" \
      source/go2backflip/data/robot/Unitree/Go2/
   ```

   Adjust the source paths if your asset cache lives in another folder such as
   `${ISAAC_PATH}/standalone_examples/api/omni.isaac.asset_browser/`

2. **From Unitree** – alternatively export the URDF provided by Unitree and
   convert it to USD with the Isaac Sim converter, then drop the resulting
   `go2.usd` into the directory above.

3. After copying the files you can verify that the asset is discoverable by
   running:

   ```bash
   python - <<'PY'
   import pathlib
   usd = pathlib.Path('source/go2backflip/data/robot/Unitree/Go2/go2.usd')
   if not usd.exists():
       raise SystemExit(f"Missing asset: {usd}")
   print(f"[OK] Found: {usd}")
   PY
   ```

Because binary USD files are ignored via `.gitignore`, contributors must follow
the steps above before training or evaluation.  This keeps Git history small
while still documenting the exact asset layout required by the tasks.
