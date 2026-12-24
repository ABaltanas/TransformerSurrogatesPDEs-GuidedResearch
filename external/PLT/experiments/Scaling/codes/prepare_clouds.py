"""Prepare all deterministic point-cloud and graph caches."""

from __future__ import annotations

import argparse

from .clouds import prepare_cloud, prepare_model_cloud
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/Scaling/configs/irregular.yaml")
    parser.add_argument("--scale", type=int, action="append")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    scales = args.scale or [int(value) for value in config["profile"]["scales"]]
    for scale in scales:
        path = prepare_cloud(config, scale, overwrite=args.overwrite)
        print(f"Prepared scale={scale} at {path}", flush=True)
        if config["profile"].get("cloud_format") == "center_compress_v1":
            for name in config["_enabled_models"]:
                print(f"Preparing {name} graph at scale={scale}...", flush=True)
                graph = prepare_model_cloud(config, scale, name, overwrite=args.overwrite)
                print(f"Prepared {graph}", flush=True)
            continue
        if "plt_compact_fixed_centers" in config["_enabled_models"]:
            print(f"Preparing fixed-center graph at scale={scale}...", flush=True)
            variant = prepare_model_cloud(
                config, scale, "plt_compact_fixed_centers", overwrite=args.overwrite
            )
            print(f"Prepared scale={scale} fixed-center graph at {variant}", flush=True)


if __name__ == "__main__":
    main()
