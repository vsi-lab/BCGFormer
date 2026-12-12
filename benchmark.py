"""Example five-seed experiment. Pass CLI options after the dataset to override defaults."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python benchmark.py DATASET [main.py options]")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("main.py")),
            "--dataset",
            sys.argv[1],
            "--epochs",
            "100",
            "--num_runs",
            "5",
            "--seed",
            "0",
            "--deterministic",
            *sys.argv[2:],
        ],
        check=True,
    )
