This directory is a placeholder for the Unitree Go2 USD asset that the
environment loads (see `go2backflip.assets.unitree.UNITREE_GO2_CFG`).  The
actual `go2.usd` and the optional `go2_description/` folder are **not** checked
into git because USD binaries are large and proprietary.

Populate the directory by copying the file from your Isaac Lab/Isaac Sim
installation or by converting the official Unitree URDF yourself.  Detailed
instructions live in `docs/ASSETS.md`.

```
source/go2backflip/data/robot/Unitree/Go2/
├── README.md              ← this file
├── go2.usd                ← copy from Isaac assets (ignored by git)
└── go2_description/       ← optional mesh/textures (ignored by git)
```
