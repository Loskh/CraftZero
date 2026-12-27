"""Execute explicitly configured stages. No checkpoint selection or promotion."""

import json
import subprocess
from argparse import Namespace
from pathlib import Path

import yaml

from craftzero.pipeline.artifacts import save, sources


def prepare(out):
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            "inference/Cargo.toml",
            "-p",
            "craftzero-ffi",
            "-p",
            "craftzero-bench",
        ],
        check=True,
    )
    save(out / "sources.json", sources(), frozen=True)


def execute(command, options):
    from craftzero.v4 import sampling

    opts = options.copy()
    out = Path(opts.pop("out"))
    if command == "prepare":
        prepare(out)
    elif command == "split":
        save(out / "split.json", sampling.split(), frozen=True)
    elif command == "scenarios":
        result = sampling.generate_cases(out, opts.get("count", 4000), opts.get("seed", 2026))
        print(result["base"], result["sizes"])
    elif command == "generate":
        from craftzero.v4.teacher import generate

        model = opts.pop("model", None)
        mode = opts.pop("mode", "neural" if model else "heuristic")
        if mode not in ("heuristic", "neural", "exit") or bool(model) != (mode != "heuristic"):
            raise ValueError(f"Check {mode} teacher mode and explicit model path")
        opts.setdefault("budget", {"heuristic": 96, "neural": 128, "exit": 512}[mode])
        opts.setdefault("explore", mode == "exit")
        generate(Path(opts.pop("scenarios")), out, mode=mode, model=model, **opts)
    elif command == "dataset":
        from craftzero.v4.dataset import compile_data

        print(json.dumps(compile_data(Path(opts["raw"]), out)["summary"]))
    elif command == "mix":
        from craftzero.v4.replay_mix import mix

        print(mix([Path(p) for p in opts.pop("sources")], Path(opts.pop("teacher")), out, **opts))
    elif command == "train":
        from craftzero.v4.train import train

        warm = opts.pop("model", None)
        args = dict(
            scratch=not warm,
            epochs=16 if not warm else 4,
            device="auto",
            seed=2026,
            batch=512,
            lr=0.0015 if not warm else 0.000024,
            filter_demos=True,
            cosine=True,
            terminal=0.75,
            anchor_kl=0.04 if warm else 0.0,
            anchor_val=0.08 if warm else 0.0,
            policy_miss_weight=1.0,
        )
        train(Namespace(name=str(out), warm=warm, **(args | opts)))
    elif command == "export":
        from craftzero.sim.conditions import VERSION
        from craftzero.v4.export_weights import export_checkpoint

        if out.suffix != ".safetensors":
            raise ValueError("Specify a .safetensors output file")
        print(json.dumps(export_checkpoint(Path(opts["model"]), out, rules_version=VERSION)))
    elif command == "evaluate":
        from craftzero.pipeline.evaluation import evaluate

        evaluate(out, **opts)
    elif command == "report":
        from craftzero.pipeline.reports import report

        report(out, [Path(p) for p in opts["inputs"]])
    else:
        raise ValueError(command)
    print(f"{command} → {out}", flush=True)


def needs_checkpoint(cmd, args):
    if cmd == "evaluate":
        return not args.get("models")
    if cmd == "generate":
        return args.get("mode") in ("neural", "exit") and not args.get("model")
    if cmd == "train" and args.get("scratch"):
        return False
    return cmd in ("train", "export") and not args.get("model")


def run(command, config, overrides):
    steps = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["steps"] if config else []
    if command == "run":
        if not steps:
            raise ValueError("Provide a nonempty --config")
    else:
        matches = [step for step in steps if step["command"] == command]
        if config and len(matches) != 1:
            raise ValueError(
                "Select a config with exactly one matching step, or supply arguments directly"
            )
        steps = [(matches[0] if matches else {"command": command}) | overrides]
    for step in steps:
        cmd = step["command"]
        args = {k: v for k, v in step.items() if k != "command"}
        if needs_checkpoint(cmd, args):
            if command == "run":
                print(f"Awaiting external checkpoint selection before {cmd}.")
                return
            raise ValueError("Specify a checkpoint, or --scratch for a new network")
        if not args.get("out"):
            raise ValueError(f"Missing --out for {cmd}")
        execute(cmd, args)
