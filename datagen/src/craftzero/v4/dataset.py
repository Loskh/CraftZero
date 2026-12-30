"""Validate every branch and rebuild canonical 131-dim (`cz-v4.1`, `kind=C`) encodings."""

import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace

import numpy as np

from craftzero.model.encoder import O1LookupMetrics
from craftzero.pipeline.artifacts import (
    digest,
    load,
    require_partition,
    save,
    sha,
    verify_data,
    version,
)
from craftzero.sim.constants import Action
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    is_action_legal,
    legal_action_mask,
)
from craftzero.sim.state import SimState
from craftzero.v4.arena import draw
from craftzero.v4.encoding import ACTIONS, encode, names
from craftzero.v4.panels import SEED
from craftzero.v4.sampling import context, verify_case
from craftzero.v4.verify import goal, robust, white

COUNTERFACTUAL_SOURCES = frozenset({"cf_opening", "cf_defer_tp"})


def is_demonstration(e, s, d=None):
    if d is not None and d.get("source") in COUNTERFACTUAL_SOURCES:
        return False
    forced = e["timing"] in ("early", "late") and s.material_miracle_available
    return e["completed"] and not forced


def is_value_observation(d=None):
    """Exclude counterfactual intervention steps from value targets."""
    if d is not None and d.get("source") in COUNTERFACTUAL_SOURCES:
        return False
    return True


def validate(c, e):
    s = replace(SimState.initial(c), material_miracle_available=e["timing"] != "off")
    env_rng = np.random.default_rng(e["seed"])
    proof = e["proof"]
    if proof["white"]:
        assert white(s, c, proof["actions"])
    if proof["guarantee"]:
        assert proof["white"] and robust(s, c, proof["actions"])
    count = 0
    for d in e["decisions"]:
        assert s.step < c.max_steps, f"Action past step limit for seed {e['seed']}"
        a = Action(d["action"])
        assert asdict(s) == d["state"] and is_action_legal(s, c, a, prune_noop=False)
        count += a == Action.MATERIAL_MIRACLE
        mask = legal_action_mask(s, c)
        mask[a] = True
        assert d["mask"] == np.flatnonzero(mask).tolist()
        pi = np.zeros(len(mask), np.float32)
        for k, p in d["policy"]:
            pi[k] = p
        assert np.all(pi >= 0) and np.isclose(pi.sum(), 1) and not pi[~mask].any()
        yield s, mask, pi, d
        s, ok = draw(s, c, a, *env_rng.random(2))
        assert d["success"] == ok and d["condition"] == s.condition
    assert count <= 1 and asdict(s) == e["final"]
    assert e["hit"] == goal(s, c) and e["completed"] == s.is_completed(c)
    assert e["quality"] == (min(1, s.quality / c.recipe.quality) if s.is_completed(c) else 0)
    assert not proof["guarantee"] or e["hit"]
    assert s.is_terminal(c) or s.step == c.max_steps, (
        f"Truncated craft: recipe={c.recipe.recipe_id}, seed={e['seed']}, "
        f"step={s.step}/{c.max_steps}, actions={len(e['decisions'])}"
    )


def terminal_choices(c, s, legal):
    wins = np.zeros_like(legal)
    viable = np.zeros_like(legal)
    for i in np.flatnonzero(legal):
        a = Action(i)
        p = action_success_rate(s, a)
        after = [
            apply_action_outcome(s, c, a, success)
            for success in (True, False)
            if (p > 0 if success else p < 100)
        ]
        wins[i] = all(goal(x, c) for x in after)
        viable[i] = any(not x.is_failed(c) for x in after)
    if wins.any():
        return wins
    return viable if viable.any() else legal


class RowBuffer:
    """Accumulate duplicate states across shards in fixed-size NumPy blocks."""

    dtype = np.dtype(
        [
            ("C", np.float32, len(names())),
            ("mask", bool, len(ACTIONS)),
            ("pi", np.float32, len(ACTIONS)),
            ("y", np.float32, 3),
            ("n", np.int64),
            ("rid", np.int64),
            ("demo_pi", np.float32, len(ACTIONS)),
            ("demos", np.int64),
            ("hits", np.int64),
            ("hit_steps", np.float64),
        ]
    )

    def __init__(self, block_size=4096):
        self.index = {}
        self.chunks = []
        self.block_size = block_size

    def __len__(self):
        return len(self.index)

    def add(self, c, s, rid, features, mask, pi, y, demo):
        total = len(self)
        i = self.index.setdefault((c, s), total)
        block, offset = divmod(i, self.block_size)
        if block == len(self.chunks):
            self.chunks.append(np.zeros(self.block_size, self.dtype))
        row = self.chunks[block][offset]
        if i == total:
            row["C"] = features
            row["rid"] = rid
        row["mask"] |= mask
        row["pi"] += pi
        row["y"][0] += y[0]
        row["y"][2] += y[2]
        if y[0] > 0.5:
            row["hits"] += 1
            row["hit_steps"] += y[1]
        row["n"] += 1
        if demo:
            row["demo_pi"] += pi
            row["demos"] += 1

    def sample(self, count, terminal=False):
        idx = np.random.default_rng(SEED).choice(len(self), count, replace=False)
        arrays = {
            k: np.concatenate([chunk[k] for chunk in self.chunks])[idx] for k in self.dtype.names
        }
        if terminal:
            keys = list(self.index)
            arrays["terminal"] = np.stack(
                [
                    terminal_choices(*keys[i], mask)
                    for i, mask in zip(idx, arrays["mask"], strict=True)
                ]
            )
            assert (
                arrays["terminal"].any(axis=1).all()
                and not arrays["terminal"][~arrays["mask"]].any()
            )
        for k in ("pi", "y"):
            arrays[k] /= arrays["n"][:, None]
        hits = arrays.pop("hits")
        hit_steps = arrays.pop("hit_steps")
        arrays["y"][:, 1] = np.where(hits > 0, hit_steps / np.maximum(1, hits), 0.0).astype(
            np.float32
        )
        arrays["demo_pi"] /= np.maximum(1, arrays["demos"])[:, None]
        arrays["demo_weight"] = (arrays["demos"] / arrays["n"]).astype(np.float32)
        assert np.allclose(arrays["demo_pi"].sum(1), (arrays["demos"] > 0))
        assert all(np.isfinite(v).all() for v in arrays.values())
        return arrays


def compile_data(source, dest):
    if not __debug__:
        raise RuntimeError("Replay validation requires Python assertions")
    meta = load(source / "manifest.json")
    cfg = load(source / "config.json")
    cases = load(source / "cases.json")
    if (
        meta["version"] != version()
        or digest(cfg) != meta["config"]
        or digest(cases) != meta["cases"]
        or len(meta["files"]) != len(cases)
    ):
        raise ValueError("Mismatched generation manifest")
    partition = require_partition(cfg)
    save(dest / "source.json", dict(raw=sha(source / "manifest.json")), frozen=True)
    if (dest / "manifest.json").is_file():
        existing = verify_data(dest)
        if (
            existing["partition"] != partition
            or existing["raw"] != sha(source / "manifest.json")
            or any(sha(source / k) != h for k, h in meta["files"].items())
        ):
            raise ValueError("Raw data changed after compilation")
        return existing
    buffers = {"train": RowBuffer(), "dev": RowBuffer()}
    summary = defaultdict(Counter)
    seen = defaultdict(set)
    for i, x in enumerate(cases):
        path = source / f"{i:06}.json.gz"
        if sha(path) != meta["files"][path.name]:
            raise ValueError(f"Changed shard {path}")
        raw = json.loads(gzip.decompress(path.read_bytes()))
        # A merged run keeps the original binary hash of every producer. Check
        # the exact configuration that was used to generate this trajectory.
        solver = cfg["solver_sha"]
        origin = dict(cfg, solver_sha=solver[path.name]) if isinstance(solver, dict) else cfg
        assert raw["case"] == x and raw["config"] == digest(origin)
        verify_case(x)
        c = context(x)
        side = "train" if i < len(cases) - cfg["dev"] else "dev"
        assert x["axis"] == ("train" if side == "train" else "unseen")
        seen[side].add(x["group"])
        assert len(raw["episodes"]) == cfg["games"]
        for j, e in enumerate(raw["episodes"]):
            assert e["seed"] == cfg["seed"] + i * cfg["games"] + j and digest(e["ctx"]) == digest(
                asdict(c)
            )
            assert e["timing"] == ("auto" if x["miracle"] == "start" else "off")
            summary[side].update(
                games=1, hit=int(e["hit"]), bust=int(not e["completed"]), states=len(e["decisions"])
            )
            for s, mask, pi, d in validate(c, e):
                if not is_value_observation(d):
                    continue
                metrics = O1LookupMetrics(**d["metrics"])
                y = np.array([e["hit"], e["final"]["step"] - s.step, e["quality"]], np.float32)
                demo = is_demonstration(e, s, d) and not (x.get("bucket") == "eye" and s.step > 0)
                buffers[side].add(c, s, x["rid"], encode(s, c, metrics), mask, pi, y, demo)
    if seen["train"] & seen["dev"]:
        raise ValueError("Recipe signature leak")
    files = {}
    for side, buf in buffers.items():
        if not len(buf):
            raise ValueError("Empty dataset")
        summary[side].update(groups=len(seen[side]), unique=len(buf))
        arrays = buf.sample(len(buf), terminal=side == "train")
        path = dest / f"{side}-mix.npz"
        np.savez_compressed(path, **arrays)
        files[path.name] = sha(path)
    result = dict(
        version=version(),
        files=files,
        raw=sha(source / "manifest.json"),
        partition=partition,
        teacher=cfg["model_sha"],
        summary=summary,
    )
    save(dest / "manifest.json", result, frozen=True)
    return result
