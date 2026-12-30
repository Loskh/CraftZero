"""Parser shared by the training module and the lightweight top-level CLI."""

from pathlib import Path

DEFAULT_QUALITY_CEILING = 1.18


def arguments(parser):
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Start a new run from an online policy")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--schema", choices=("cz-policy-v1", "cz-policy-v2"), default="cz-policy-v1")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--value-hidden", type=int, default=192)
    parser.add_argument("--win-bce-weight", type=float, default=0.15)
    parser.add_argument(
        "--extra-blocks",
        type=int,
        default=0,
        help="With --init, append identity residual blocks before training",
    )
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument(
        "--max-steps",
        type=int,
        choices=(80, 128),
        default=80,
        help="Safety limit per craft, independent of PPO rollout length (default 80)",
    )
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.00045)
    parser.add_argument("--min-lr", type=float, default=0.00004)
    parser.add_argument("--max-lr", type=float, default=0.001)
    parser.add_argument("--kl", type=float, default=0.012)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gae", type=float, default=0.95)
    parser.add_argument("--entropy", type=float, default=0.016)
    parser.add_argument("--end-entropy", type=float, default=0.004)
    parser.add_argument("--anneal", type=int, default=1200)
    parser.add_argument("--step-cost", type=float, default=0.0015)
    parser.add_argument(
        "--observe-cost",
        type=float,
        default=0.0,
        help="Extra training cost for every Observe action",
    )
    parser.add_argument(
        "--late-policy-weight",
        type=float,
        default=1.0,
        help="Relative actor weight for decisions with at most 16 steps remaining",
    )
    parser.add_argument(
        "--bust-penalty",
        type=float,
        default=0.0,
        help="Additional terminal cost for failing to complete a craft during training",
    )
    parser.add_argument(
        "--miss-penalty",
        type=float,
        default=0.0,
        help="Extra training cost for every missed goal, including incomplete crafts",
    )
    parser.add_argument("--synthetic", type=float, default=0.75)
    parser.add_argument(
        "--quality-ceiling",
        type=float,
        default=DEFAULT_QUALITY_CEILING,
        help="Upper multiplier for quality targets in ordinary synthetic endgame tasks",
    )
    parser.add_argument(
        "--hard-replay",
        type=float,
        default=0.0,
        help="Share of real Train resets from cases the initial policy wins 1–14 times in 16",
    )
    parser.add_argument(
        "--long-progress",
        type=float,
        default=0.0,
        help="Fraction of synthetic episodes with higher progress and lower quality requirements",
    )
    parser.add_argument(
        "--leveling",
        type=float,
        default=0.0,
        help="Disjoint share of synthetic tasks using crafter levels below 100",
    )
    parser.add_argument(
        "--muscle-open",
        type=float,
        default=0.0,
        help="Training-only fraction of progress-heavy starts constrained to legal Muscle Memory",
    )
    parser.add_argument(
        "--condition-dropout",
        type=float,
        default=0.0,
        help="Probability of dropping a random strict subset of special conditions in synthetic training episodes",
    )
    parser.add_argument(
        "--normal-jitter",
        type=float,
        default=0.0,
        help="Probability of redrawing Good/Excellent rates in synthetic regular 4-orb training episodes",
    )
    parser.add_argument(
        "--group-adv-norm",
        action="store_true",
        help="Normalize PPO advantages separately by force_normal (x[56]) dynamics group",
    )
    parser.add_argument("--difficulty", type=float, default=0.15)
    parser.add_argument("--ramp", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=64)
    parser.add_argument("--eval-seeds", type=int, default=8)
    parser.add_argument("--eval-base", type=int, default=400000)
    parser.add_argument("--env-lib", type=Path, help="Optional explicit path to native VectorEnv library")
    parser.add_argument(
        "--exit-dataset",
        type=Path,
        help="Optional compiled Train-only ExIt .npz for auxiliary MCTS policy/value distillation during PPO",
    )
    parser.add_argument("--exit-pi-weight", type=float, default=0.0)
    parser.add_argument("--exit-val-weight", type=float, default=0.0)
    parser.add_argument("--exit-batch", type=int, default=1024)
    parser.add_argument("--exit-rescued-weight", type=float, default=3.0)
    parser.add_argument(
        "--exit-target-temp",
        type=float,
        default=1.0,
        help="Temperature for ExIt policy targets: above 1 softens them, below 1 sharpens them",
    )
    parser.add_argument("--exit-wins-only", action="store_true")
    parser.add_argument(
        "--exit-divergence-only",
        action="store_true",
        help="Apply the ExIt policy loss only where the search and student top actions differ",
    )
    parser.add_argument(
        "--exit-steps",
        type=int,
        default=16,
        help="Auxiliary ExIt optimizer steps after each PPO update",
    )
    parser.add_argument(
        "--exit-anchor-kl",
        type=float,
        default=0.25,
        help="Weight of the KL anchor to the post-PPO policy on rollout states during ExIt steps",
    )
    return parser
