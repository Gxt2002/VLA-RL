#!/usr/bin/env python3
"""Print final TensorBoard scalar values from task-3 experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize(root: Path) -> None:
    """Print the last scalar value for every event file below ``root``."""
    event_files = sorted(root.rglob("events.out.tfevents.*"))
    if not event_files:
        raise SystemExit(f"No TensorBoard event files found below {root}")

    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        scalars = {
            tag: accumulator.Scalars(tag)[-1].value
            for tag in accumulator.Tags()["scalars"]
            if accumulator.Scalars(tag)
        }
        print(event_file)
        for tag, value in sorted(scalars.items()):
            print(f"  {tag}: {value}")


def main() -> None:
    """Parse CLI arguments and summarize matching TensorBoard runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Run directory to scan recursively")
    args = parser.parse_args()
    summarize(args.root.resolve())


if __name__ == "__main__":
    main()
