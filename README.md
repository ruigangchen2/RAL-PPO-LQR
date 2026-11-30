# RAL-PPO-LQR

## Reproduce the five figures

Use **Python 3.12**. Start in the downloaded repository root, where `README.md`, `requirements.txt`, and `reproduce.py` are located. The [figure reproduction package](figure_reproduction/) includes the plotting code, data, model assets, and five reference PDFs.

### macOS and Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

The PDFs are written under `figure_reproduction/output/`. Plotting uses the bundled data and runs locally without Isaac Sim. See the [figure list and data notes](figure_reproduction/README.md).

## Original Corner Jump package

The original 750-checkpoint Isaac simulation performs two consecutive 1 m hops along +Y and then +X. The replay uses seed 964 and simulation environment 45.

### Original files

| Path | Contents |
| --- | --- |
| [logs/corner_jump/](logs/corner_jump/) | Full 404-frame simulation trace at 5 ms intervals, event indices, pose samples, and column definitions |
| [codex/](codex/) | Python plotting script, dependencies, and robot mesh asset |
| [figures/corner_jump.png](figures/corner_jump.png) | 300 dpi Corner Jump figure |

### Reproduce the original Corner Jump PNG

Use Python 3.12. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r codex/requirements.txt
.venv/bin/python codex/plot_corner_jump.py
```

The script writes `figures/corner_jump.png`. Pass `--output /path/to/figure.png` to choose another file. Fonts can vary across systems.

The figure shows the 3D foot trajectory, body pitch and roll, simulated body angular rates, world-frame horizontal velocity, and individual motor thrust. Each motor trace uses the applied thrust from the simulator, divided by the total robot weight with `m = 0.163 kg` and `g = 9.81 m/s²`. The figure stops at 2.010 s, one sample before the second touchdown at 2.015 s. The full trace includes the touchdown frame and the PPO CTBR commands. See the [data dictionary](logs/corner_jump/data_dictionary.md) for column definitions.

![Corner Jump trajectory and time histories](figures/corner_jump.png)
