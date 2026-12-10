import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(seed, rows, shift):
    rng = np.random.default_rng(seed)
    tasks = np.clip(rng.poisson(12, rows), 1, None)
    expected = rng.uniform(8, 110, rows)
    logged = expected * rng.uniform(.25, 1.4, rows)
    days = rng.integers(1, 21, size=rows)
    blocked = np.minimum(tasks, rng.poisson(2.2, rows))
    changes = rng.poisson(1.6, rows)
    team = rng.integers(2, 13, size=rows)
    history = rng.beta(2.2, 4.8, rows)
    if shift:
        days = rng.integers(1, 8, size=rows)
        changes += 3
    score = (0.28 * tasks + 0.16 * (expected - logged) + 1.2 * blocked + .95 * changes
             - .72 * days - .45 * team + 5.5 * history - 4.4)
    # In v2 an external rescheduling policy reverses many outcomes. This
    # deliberately combines input drift with a change in the target relationship.
    actual_risk = (-score + 1.5 if shift else score) + rng.normal(0, 1.8, rows)
    return pd.DataFrame(dict(open_tasks=tasks, estimated_hours=expected.round(2), logged_hours=logged.round(2),
                             days_left=days, blocked_tasks=blocked, scope_changes=changes, team_size=team,
                             past_delay_rate=history.round(5), late=(actual_risk > 0).astype(int)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--shift", action="store_true")
    args = parser.parse_args()
    frame = generate(args.seed, args.rows, args.shift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"{args.out}: {len(frame)} rows, {frame.late.mean():.3f} share late")
