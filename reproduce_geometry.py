"""Reproduce the complete exploratory experiment on one GPU (~25 minutes)."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduction"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output must be empty; existing results are preserved")
    output.mkdir(parents=True, exist_ok=True)

    def run(script, *arguments):
        subprocess.run([sys.executable, script, *map(str, arguments)], cwd=ROOT, check=True)

    audit = output / "geometry_audit"
    training = output / "cylindrical_matched"
    frozen = output / "frozen_geometry"
    matched = output / "matched_geometry_test"
    diagnostics = output / "geometry_diagnostics"
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    run("evaluate.py", "synthetic", "--device", args.device, "--output", output / "inherited_synthetic_test")
    run("geometry_audit.py", "--device", args.device, "--iterations", 3000, "--output", audit)
    run("train.py", "--device", args.device, "--config", audit / "cylindrical_matched.yaml", "--output", training)
    run("run_geometry_experiment.py", "--device", args.device, "--audit", audit / "audit.json", "--output", frozen)
    run("run_geometry_experiment.py", "--device", args.device, "--audit", audit / "audit.json", "--matched", training / "best.pt",
        "--geometries", "cylindrical", "--output", matched)
    run("geometry_diagnostics.py", "--device", args.device, "--audit", audit / "audit.json", "--output", diagnostics)
    run("summarize_geometry_experiment.py", "--frozen", frozen, "--classical", frozen, "--audit", audit,
        "--matched", matched, "--diagnostics", diagnostics, "--output", output / "report")
    print("COMPLETE", output / "report/report.md", flush=True)


if __name__ == "__main__":
    main()
