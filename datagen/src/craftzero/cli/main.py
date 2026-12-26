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
    p_srv.add_argument("--sims", type=int, default=192)
    p_srv.add_argument("--threads", type=int, default=4)
    p_srv.add_argument("--log-dir", default="logs/serve")
    p_srv.add_argument("--no-log", action="store_true")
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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
