"""Regenerate the five RA-L figures using the bundled inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HARDWARE = ROOT / "Editable_Hardware_Figures_20261125"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    output_dir = parser.parse_args().output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = (
        (ROOT / "03_square_route" / "plot_square_route.py",
         "--output", output_dir / "06_square_route_hardware_trajectory"),
        (ROOT / "01_turn_and_roll_pitch" / "plot_750_simulation_corner.py",
         "--output", output_dir / "QH45_750_simulation_corner.pdf"),
        (HARDWARE / "03_jump_trajectory.py", "--output-dir", output_dir),
        (HARDWARE / "plot_landing_comparison.py", "--output-dir", output_dir),
        (ROOT / "02_power_and_motor_thrust" / "plot_power_and_motor_thrust.py",
         "--output", output_dir / "02_power_and_motor_thrust.pdf"),
    )
    for script, option, destination in steps:
        print(f"Running {script.name}", flush=True)
        subprocess.run([sys.executable, str(script), option, str(destination)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
