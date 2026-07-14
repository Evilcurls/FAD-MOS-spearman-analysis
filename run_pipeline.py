"""
run_pipeline.py
===============
One-click entry point for the FAD × MOS analysis system.

Usage:
    python run_pipeline.py              # Run full pipeline + start web app
    python run_pipeline.py --compute    # Run computation only (no web app)
    python run_pipeline.py --web        # Start web app only (skip computation)
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(description, script):
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}\n")
    result = subprocess.run([sys.executable, script], cwd=str(Path(__file__).parent))
    if result.returncode != 0:
        print(f"\n[ERROR] {description} failed with exit code {result.returncode}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="FAD × MOS Analysis Pipeline")
    parser.add_argument("--compute", action="store_true", help="Run computation only")
    parser.add_argument("--web", action="store_true", help="Start web app only")
    args = parser.parse_args()

    if args.web:
        # Web only
        run_step("Starting Web Application", "app.py")
        return

    # Full pipeline or compute only
    print("\n" + "=" * 60)
    print("  FAD × MOS Analysis Pipeline")
    print("=" * 60)

    run_step("Step 1/3: Extracting Audio Embeddings", "compute_embeddings.py")
    run_step("Step 2/3: Computing FAD Scores", "compute_fad.py")
    run_step("Step 3/3: Computing Analysis (MOS + Correlation + Outliers)", "compute_analysis.py")

    if not args.compute:
        run_step("Step 4/4: Starting Web Application", "app.py")
    else:
        print("\n" + "=" * 60)
        print("  Pipeline Complete! Output files in output/")
        print("=" * 60)
        print("\n  To start the web app, run: python app.py")


if __name__ == "__main__":
    main()
