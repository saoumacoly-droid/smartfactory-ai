"""Generate a reproducible, fictitious factory sensor dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["machine_type", "temperature_c", "vibration_mm_s", "speed_rpm",
            "torque_nm", "tool_wear_min", "hours_since_service", "load_pct"]
TARGET = "failure_next_24h"
NUMERIC = FEATURES[1:]
BOUNDS = {
    "temperature_c": (20, 130), "vibration_mm_s": (0, 15),
    "speed_rpm": (200, 5000), "torque_nm": (0, 150),
    "tool_wear_min": (0, 400), "hours_since_service": (0, 2000),
    "load_pct": (0, 100),
}
TYPES = ["Assembly", "Press", "Conveyor"]

def generate(seed=42, machines=90, readings=120):
    rng = np.random.default_rng(seed)
    records = []
    for i in range(machines):
        kind = TYPES[i % len(TYPES)]
        baseline = rng.normal(0, .20)
        # Independent daily snapshots, not a continuous degradation simulation.
        for day in range(readings):
            stress = rng.normal(baseline, 1)
            load = np.clip(rng.normal(65 + 9*stress, 12), 15, 100)
            service = rng.uniform(0, 950)
            wear = np.clip(.22*service + rng.normal(20, 37), 0, 350)
            temp = np.clip(50 + .27*load + 5*stress + rng.normal(0, 5), 25, 120)
            vibration = np.clip(2 + .018*load + .007*wear + .7*stress + rng.normal(0,.65), .1, 13)
            speed = np.clip(rng.normal(1500 + (kind=="Conveyor")*500 - 55*stress, 180), 500, 3000)
            torque = np.clip(15 + .48*load + 4*stress + rng.normal(0,7), 2, 125)
            # Failure is sampled probabilistically, with an unobserved shock.
            logit = (-3.5 + .075*(temp-68) + .53*(vibration-4)
                     + .009*(wear-115) + .0012*(service-450)
                     + .034*(torque-45) + .7*((temp>80) & (vibration>5))
                     + rng.normal(0,.65))
            probability = 1/(1+np.exp(-logit))
            records.append([f"SF-{i+1:03}", pd.Timestamp("2025-01-01")+pd.Timedelta(days=day),
                            kind, round(temp,2), round(vibration,2), round(speed,1),
                            round(torque,2), round(wear,1), round(service,1),
                            round(load,2), int(rng.random()<probability)])
    return pd.DataFrame(records, columns=["machine_id","snapshot_date",*FEATURES,TARGET])

if __name__ == "__main__":
    path = ROOT/"data"/"synthetic_factory.csv"
    path.parent.mkdir(exist_ok=True)
    generate().to_csv(path,index=False)
    print(f"Saved {path}")
