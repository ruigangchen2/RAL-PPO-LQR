# RAL-PPO-LQR

Corner Jump figure, source trace, and local plotting code for the 750-checkpoint Isaac simulation. The robot performs two consecutive 1 m hops along +Y and then +X. The replay uses seed 964 and simulation environment 45.

## Reproduce the four figures

[Figure reproduction package](figure_reproduction/) includes the four reference PDFs, Python plotting code, source data, and model assets. Follow its Python 3.12 setup instructions, then run `reproduce.py` to regenerate all four figures locally.

## Contents

| Path | Contents |
| --- | --- |
| [logs/corner_jump/](logs/corner_jump/) | Full 404-frame simulation trace at 5 ms intervals, event indices, pose samples, and column definitions |
| [codex/](codex/) | Python plotting script, dependencies, and robot mesh asset |
| [figures/corner_jump.png](figures/corner_jump.png) | 300 dpi Corner Jump figure |

## Reproduce the figure locally

Use Python 3.12. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r codex/requirements.txt
.venv/bin/python codex/plot_corner_jump.py
```

The script writes `figures/corner_jump.png`. Pass `--output /path/to/figure.png` to choose another file. Fonts can vary across systems.

The figure shows the 3D foot trajectory, body pitch and roll, simulated body angular rates, world-frame horizontal velocity, and individual motor thrust. Each motor trace uses the applied thrust from the simulator, divided by the total robot weight with `m = 0.163 kg` and `g = 9.81 m/s²`. The figure stops at 2.010 s, one sample before the second touchdown at 2.015 s. The full trace includes the touchdown frame and the PPO CTBR commands. See the [data dictionary](logs/corner_jump/data_dictionary.md) for column definitions.

![Corner Jump trajectory and time histories](figures/corner_jump.png)
