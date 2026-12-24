"""Launch isolated profile subprocesses for a model/scale selection."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="experiments/Scaling/configs/irregular.yaml"
    )
    parser.add_argument("--model", action="append")
    parser.add_argument("--scale", action="append", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--flops-only", action="store_true")
    parser.add_argument("--flop-counter", choices=("lightweight", "pytorch"),
                        default="lightweight")
    parser.add_argument("--validate-flops", action="store_true")
    parser.add_argument("--cloud-cache-root")
    parser.add_argument("--rebuild-cloud-cache", action="store_true")
    arguments = parser.parse_args()
    if arguments.validate_flops and not arguments.flops_only:
        parser.error("--validate-flops requires --flops-only")
    if (arguments.cloud_cache_root or arguments.rebuild_cloud_cache) and not arguments.flops_only:
        parser.error("Cache recovery options require --flops-only")
    config = load_config(arguments.config)
    models = arguments.model or config["_enabled_models"]
    scales = arguments.scale or [int(value) for value in config["profile"]["scales"]]
    failures = 0
    for model in models:
        for scale in scales:
            repeats = range(int(config["profile"]["repeats"]))
            if arguments.flops_only:
                directory = resolve_path(config["profile"]["result_root"]) / model / f"scale_{scale:03d}"
                repeats = sorted(int(path.stem.removeprefix("repeat_"))
                                 for path in directory.glob("repeat_*.json"))
                if not repeats:
                    failures += 1
                    print(f"No existing results to recount in {directory}", flush=True)
                    continue
            for repeat in repeats:
                command = [
                    sys.executable,
                    "-m",
                    "experiments.Scaling.codes.profile_one",
                    "--config",
                    str(Path(arguments.config)),
                    "--model",
                    model,
                    "--scale",
                    str(scale),
                    "--repeat",
                    str(repeat),
                    "--device",
                    arguments.device,
                ]
                if arguments.overwrite:
                    command.append("--overwrite")
                if arguments.flops_only:
                    command.append("--flops-only")
                if arguments.validate_flops:
                    command.append("--validate-flops")
                if arguments.cloud_cache_root:
                    command.extend(["--cloud-cache-root", arguments.cloud_cache_root])
                if arguments.rebuild_cloud_cache:
                    command.append("--rebuild-cloud-cache")
                command.extend(["--flop-counter", arguments.flop_counter])
                print(" ".join(command), flush=True)
                completed = subprocess.run(command, check=False)
                if completed.returncode:
                    failures += 1
                    print(
                        f"profile failed: model={model} scale={scale} "
                        f"repeat={repeat}",
                        flush=True,
                    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
