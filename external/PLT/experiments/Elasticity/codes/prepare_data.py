"""Prepare compact sample-specific Elasticity graph caches."""

from __future__ import annotations

import argparse

from .plt_config import default_config, load_config
from .data import prepare_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_config()))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_data(load_config(args.config), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
