"""Generate a small, reproducible example. No real process records are used."""

from pathlib import Path

import numpy as np
import pandas as pd


def sample(n=600, seed=42):
    rng = np.random.default_rng(seed)
    material = rng.choice(["Steel", "Aluminum", "Brass"], n, p=[0.48, 0.34, 0.18])
    spindle = rng.integers(1800, 6801, n)
    feed = rng.integers(120, 751, n)
    wear = rng.uniform(0.02, 0.9, n)
    vibration = 0.3 + 1.8 * wear + 0.00021 * spindle + rng.normal(0, 0.23, n)
    temperature = 22 + 0.012 * feed + 4.2 * wear + rng.normal(0, 1.3, n)
    roughness = (
        0.17
        + 5.1 * feed / spindle
        + 0.72 * wear**2
        + 0.22 * (material == "Steel")
        + 0.46 * (vibration > 2.45)
        + rng.normal(0, 0.13, n)
    )
    table = pd.DataFrame(
        {
            "material": material,
            "spindle_rpm": spindle,
            "feed_mm_min": feed,
            "tool_wear_mm": wear.round(3),
            "vibration_mm_s": vibration.round(3),
            "coolant_deg_c": temperature.round(2),
            "roughness_um": roughness.round(3),
            "inspection": np.where(roughness.round(3) > 1.5, "Review", "Pass"),
        }
    )
    table.loc[rng.choice(n, 12, replace=False), "coolant_deg_c"] = np.nan
    return table


if __name__ == "__main__":
    sample().to_csv(Path(__file__).with_name("machining.csv"), index=False)
