from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "landing"
OUT = ROOT / "output"
LABELS = ["End-to-end PPO", "PPO (CTBR) + LQR"]
COLORS = dict(zip(LABELS, ["#4CA3D9", "#E5892D"]))
MARKERS = dict(zip(LABELS, ["o", "D"]))


def load_points():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    paper = pd.read_csv(DATA / "paper_0p8_to_1p4m_landing_points_digitized.csv")
    hops = pd.read_csv(DATA / "v40_hop_metrics.csv")
    stationary = hops.loc[hops["type"].eq("stationary")]
    ctbr = pd.DataFrame({
        "controller": LABELS[1],
        "target_height_m": 1.0,
        "dx_m": stationary["landing_dx_m"],
        "dy_m": stationary["landing_dy_m"],
        "radial_error_m": stationary["landing_error_m"],
    })
    return pd.concat([paper.loc[paper["controller"].eq(LABELS[0])], ctbr], ignore_index=True)
