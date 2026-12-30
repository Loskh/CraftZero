from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="craftzero", description="CraftZero V4.1+ CLI")
    sub = p.add_subparsers(dest="command", required=True)

    from craftzero.rl.options import arguments as policy_arguments

    policy_arguments(
        sub.add_parser("learn-policy", help="Train a policy with the native simulator")
    )
    policy_export = sub.add_parser("export-policy", help="Export a policy for Rust inference")
    policy_export.add_argument("--model", type=Path, required=True)
    policy_export.add_argument("--out", type=Path, required=True)

    for command, arguments in {
        "prepare": "",
        "split": "",
        "scenarios": "count seed",
        "generate": "scenarios mode model workers games budget dev seed solve_nodes infer_device explore",
        "paired-exit": "scenarios model bench seed games budget workers dev solve_nodes indices temperature opening defer_tp",
        "collect": "scenarios num_parts parts workers reserve_mib games budget dev seed solve_nodes",
        "merge": "scenarios num_parts inputs games budget dev seed solve_nodes",
        "collect-dev": "scenarios num_parts workers reserve_mib games budget dev seed solve_nodes extra_games",
        "extend-dev": "scenarios num_parts raw extra games budget dev seed solve_nodes extra_games",
        "dataset": "raw",
        "mix": "teacher sources share decay seed",
        "train": "data model scratch epochs batch seed device lr anchor_kl anchor_val terminal policy_miss_weight",
        "evaluate": "models panel scenarios sims seeds threads limit serial_lat_seeds max_steps",
        "export": "model",
        "report": "inputs",
        "run": "",
    }.items():
        cmd = sub.add_parser(command, argument_default=argparse.SUPPRESS)
        if command in ("split", "scenarios"):
            cmd.add_argument(
                "--dataset",
                choices=("v1", "v2"),
                help="Frozen V2 (default), or V1 for earlier and custom-sized runs",
            )
        cmd.add_argument("--config", required=command == "run")
        if command != "run":
            cmd.add_argument("--out")
        for field in arguments.split():
            kw = {}
            if field == "max_steps":
                kw.update(type=int, choices=(80, 128), help="Comparison step limit (default 80)")
            elif field in {
                "count",
                "num_parts",
                "seed",
                "workers",
                "reserve_mib",
                "games",
                "extra_games",
                "budget",
                "dev",
                "solve_nodes",
                "epochs",
                "batch",
                "sims",
                "seeds",
                "serial_lat_seeds",
                "threads",
                "limit",
            }:
                kw["type"] = int
            elif field in {
                "temperature",
                "opening",
                "defer_tp",
                "lr",
                "anchor_kl",
                "anchor_val",
                "share",
                "decay",
                "terminal",
                "policy_miss_weight",
            }:
                kw["type"] = float
            elif field in {"models", "sources", "inputs"}:
                kw["nargs"] = "+"
            elif field in {"scratch", "explore"}:
                kw["action"] = "store_true"
            cmd.add_argument("--" + field.replace("_", "-"), **kw)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "learn-policy":
        from craftzero.rl.learn import run as learn

        return learn(args)
    if args.command == "export-policy":
        from craftzero.rl.network import export

        if args.out.exists():
            raise SystemExit(f"Output already exists: {args.out}")
        export(args.model, args.out)
        return 0
    from craftzero.v4.cycle import run

    values = vars(args).copy()
    try:
        run(values.pop("command"), values.pop("config", None), values)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
