# RA-L figure reproduction

This directory is self-contained for regenerating the five figures below. Use Python **3.12** and run the commands from this directory. The [repository root](../) also has a launcher and install instructions. Install the pinned dependencies once. Rendering runs locally and reads the bundled data and geometry files.

## macOS and Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

Generated files appear in `output/`. Pass `--output-dir` to write them elsewhere. The checked-in PDFs are the original local reference exports. System font differences can affect typography in the simulation figure.

| Reference PDF | Entry point | Data and plotting notes |
| --- | --- | --- |
| [06_square_route_hardware_trajectory.pdf](reference_figures/06_square_route_hardware_trajectory.pdf) | [plot_square_route.py](03_square_route/plot_square_route.py) | The square-run flight and command logs are in `shared_v41_square_run/`. The current plot shows hops 1–21. The blue and green rings have radii of 5 and 10 cm around each commanded landing point. The gray line labeled “Foot trajectory” follows the original display convention using the logged fused body XY trajectory. |
| [QH45_750_simulation_corner.pdf](reference_figures/QH45_750_simulation_corner.pdf) | [plot_750_simulation_corner.py](01_turn_and_roll_pitch/plot_750_simulation_corner.py) | The simulator trace and replay event indices are in `logs/750_sim_ctbr_motors/`. The Hopper geometry is in `logs/G6_750_corner_plots/assets/`. See the [trace data dictionary](logs/750_sim_ctbr_motors/data_dictionary.md). |
| [hardware_3d_jump_trajectory_hops_07_10.pdf](reference_figures/hardware_3d_jump_trajectory_hops_07_10.pdf) | [03_jump_trajectory.py](Editable_Hardware_Figures_20261125/03_jump_trajectory.py) | The hardware flight and command logs, STL geometry, and cached display meshes are in `Editable_Hardware_Figures_20261125/data/jump/`. The display arcs are fitted from the logged trajectory and the model silhouettes are aligned to their local tangents. |
| [landing_error_and_distribution.pdf](reference_figures/landing_error_and_distribution.pdf) | [plot_landing_comparison.py](Editable_Hardware_Figures_20261125/plot_landing_comparison.py) | The recorded landing metrics and digitized paper comparison data are in `Editable_Hardware_Figures_20261125/data/landing/`. |
| [02_power_and_motor_thrust.pdf](reference_figures/02_power_and_motor_thrust.pdf) | [plot_power_and_motor_thrust.py](02_power_and_motor_thrust/plot_power_and_motor_thrust.py) | PPO uses the digitized paper traces. PPO + LQR uses measured voltage and current, PWM commands, and run-specific motor and mass parameters for its thrust estimate. [Inputs and calculation notes](02_power_and_motor_thrust/) |

The larger hardware CSV files are stored as lossless `.csv.gz` files and are read directly by pandas.
