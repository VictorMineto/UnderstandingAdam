"""Run the experiment suite from the command line."""
import argparse
import json
from pathlib import Path

from .experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=["smoke","standard","full"],default="standard")
    parser.add_argument("--output",type=Path,default=Path("runs"))
    args = parser.parse_args()
    print(json.dumps(run_experiments(args.output,args.profile),indent=2))


if __name__ == "__main__":
    main()
