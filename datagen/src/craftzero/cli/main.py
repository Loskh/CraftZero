from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="craftzero", description="CraftZero V4.1+ CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Run local HTTP inference server for Craftimizer")
    p_srv.add_argument(
        "--checkpoint",
        default="runs/v4/exit44_soup/best.pt",
        help="Path to CraftZero .pt checkpoint (default: runs/v4/exit44_soup/best.pt)",
    )
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=18421)
    p_srv.add_argument("--sims", type=int, default=512)
    p_srv.add_argument("--threads", type=int, default=4)
    p_srv.add_argument("--log-dir", default="logs/serve")
    p_srv.add_argument("--no-log", action="store_true")
    for command, arguments in {
        "prepare": "",
        "split": "",
        "scenarios": "count seed",
        "generate": "scenarios mode model workers games budget dev seed solve_nodes infer_device explore",
        "dataset": "raw",
        "mix": "teacher sources share decay seed",
        "train": "data model scratch epochs batch seed device lr anchor_kl anchor_val terminal policy_miss_weight",
        "evaluate": "models panel scenarios sims seeds threads limit",
        "export": "model",
        "report": "inputs",
        "run": "",
    }.items():
        cmd = sub.add_parser(command, argument_default=argparse.SUPPRESS)
        cmd.add_argument("--config", required=command == "run")
        if command != "run":
            cmd.add_argument("--out")
        for field in arguments.split():
            kw = {}
            if field in {
                "count",
                "seed",
                "workers",
                "games",
                "budget",
                "dev",
                "solve_nodes",
                "epochs",
                "batch",
                "sims",
                "seeds",
                "threads",
                "limit",
            }:
                kw["type"] = int
            elif field in {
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
    if args.command == "serve":
        import uvicorn

        from craftzero.serve import create_serve_app

        ckpt = Path(args.checkpoint)
        if not ckpt.is_file():
            raise SystemExit(f"Checkpoint not found: {ckpt}")
        log_dir = None if args.no_log else args.log_dir
        app = create_serve_app(
            ckpt,
            default_sims=int(args.sims),
            oracle_threads=int(args.threads),
            log_dir=log_dir,
        )
        uvicorn.run(app, host=args.host, port=int(args.port))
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
