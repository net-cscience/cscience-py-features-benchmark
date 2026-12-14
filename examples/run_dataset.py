"""Compare two YOLOE template sets on a video collection."""

import argparse
from pathlib import Path

from cscience.features.benchmark.cli import add_dataset_arguments, run_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser, Path(__file__).resolve().parents[1])
    run_dataset(parser, **vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
