"""Validate every branch and rebuild canonical 131-dim (`cz-v4.1`, `kind=C`) encodings."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from craftzero.model.encoder import O1LookupMetrics
from craftzero.sim.conditions import VERSION
from craftzero.sim.constants import Action
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    is_action_legal,
    legal_action_mask,
)
from craftzero.sim.state import SimState
from craftzero.v4.arena import draw
from craftzero.v4.encoding import ACTIONS, SCHEMA, encode, names
from craftzero.v4.materials import qualities, tables
from craftzero.v4.panels import ROOT, SEED, group
from craftzero.v4.sampling import (
    adaptive_generation_indices,
    environment,
    generation_indices,
    scenario,
    variant,
)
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
    stream = np.random.default_rng(e["seed"]).random((c.max_steps + 12, 2))
    proof = e["proof"]
    if proof["white"]:
        assert white(s, c, proof["actions"])
    if proof["guarantee"]:
        assert proof["white"] and robust(s, c, proof["actions"])
    count = 0
    for d, (u, v) in zip(e["decisions"], stream[: len(e["decisions"])], strict=True):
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
        s, ok = draw(s, c, a, u, v)
        assert d["success"] == ok and d["condition"] == s.condition
    assert count <= 1 and asdict(s) == e["final"]
    assert e["hit"] == goal(s, c) and e["completed"] == s.is_completed(c)
    assert e["quality"] == (min(1, s.quality / c.recipe.quality) if s.is_completed(c) else 0)
    assert not proof["guarantee"] or e["hit"]
    assert s.is_terminal(c) or s.step >= c.max_steps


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


def compile_data(name, out, count=None, terminal=False):
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    dest = ROOT / out
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "validated"
        staged.mkdir()
        _compile(name, staged, count, terminal)
        staged.rename(dest)


def _compile(name, dest, count, terminal=False):
    source = ROOT / name
    cfg = json.loads((source / "config.json").read_text())
    assert (cfg["schema"], cfg["version"], cfg["actions"]) == (SCHEMA, VERSION, list(ACTIONS))
    paths = sorted(source.glob("*.json.gz"))
    if count:
        assert len(paths) == count
    assert paths
    if "generation" in cfg:
        shards_per_gen = int(cfg.get("shards", 48))
        mech_weights_raw = cfg.get("mech_weights")
        mech_weights = (
            json.loads(mech_weights_raw) if isinstance(mech_weights_raw, str) else mech_weights_raw
        )
        expected = (
            adaptive_generation_indices(
                cfg["generation"], count=shards_per_gen, mech_weights=mech_weights
            )
            if mech_weights
            else generation_indices(cfg["generation"], count=shards_per_gen)
        )
        assert 1 <= cfg["games"] <= 100
        assert sorted(path.name for path in paths) == sorted(f"{i:05}.json.gz" for i in expected)
    if cfg["materials"] != tables()[1]:
        raise ValueError("Changed recipe material table")

    excluded = []
    skill_pairs = []
    totals = defaultdict(Counter)
    strata = defaultdict(Counter)
    buckets = defaultdict(RowBuffer)
    for path in paths:
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        i = data["index"]
        assert path.name == f"{i:05}.json.gz"
        x = scenario(i, cfg["seed"])
        if "generation" in cfg:
            assert x.axis == "train"
        assert asdict(x) == data["case"] and list(group(x.rid)) == data["group"]
        if x.stats.level < 55 and x.stats.specialist:
            excluded.append(dict(index=i, reason="specialist below level 55", games=cfg["games"]))
            continue
        paired = Counter()
        trials = defaultdict(dict)
        for e in data["episodes"]:
            ctx, band, timing, trial = variant(x, i, e["j"], cfg["seed"])
            assert e["arm"] in (
                ("control", "mix") if band in ("white", "scarce", "rich") else ("both",)
            )
            if e["arm"] == "control":
                assert band in ("white", "scarce", "rich")
                band = "base"
            assert (e["band"], e["timing"], e["seed"]) == (band, timing, trial)
            c = environment(ctx, band, trial)
            assert json.loads(json.dumps(asdict(c))) == e["ctx"]
            assert c.starting_quality in qualities(x.rid, c.recipe.quality)
            proof = e["proof"]
            stats = dict(
                games=1,
                states=len(e["decisions"]),
                hit=int(e["hit"]),
                bust=int(not e["completed"]),
                white=int(proof["white"]),
                guarantee=int(proof["guarantee"]),
            )
            arms = ("mix", "control") if e["arm"] == "both" else (e["arm"],)
            if "mix" in arms:
                trials[trial][timing] = (
                    c,
                    e["hit"],
                    e["completed"],
                    sum(d["action"] == Action.MATERIAL_MIRACLE for d in e["decisions"]),
                )
            for arm in arms:
                paired[arm, e["j"]] += 1
                key = f"{x.axis}/{arm}"
                totals[key].update(stats)
                for dim in (
                    f"rid/{x.rid}/{c.stats.specialist}",
                    f"expert/{c.recipe.is_expert}/{c.stats.specialist}",
                    f"mechanism/{data['mechanism']}/{proof['difficulty']}",
                    f"status/{proof['status']}",
                    f"difficulty/{proof['difficulty']}",
                    f"target/{x.ratio}",
                    f"initial/{c.starting_quality > 0}",
                    f"skill/{timing}",
                    f"band/{'four' if c.recipe.force_normal and timing == 'off' else 'other'}/{band}",
                ):
                    strata[key + "/" + dim].update(stats)
            for s, mask, pi, d in validate(c, e):
                demo = int(is_demonstration(e, s, d))
                keep_val = is_value_observation(d)
                m = O1LookupMetrics(**d["metrics"])
                feat = encode(s, c, m)
                y = np.array([e["hit"], e["final"]["step"] - s.step, e["quality"]], np.float32)
                for arm in arms:
                    key = f"{x.axis}/{arm}"
                    totals[key].update(
                        dict(
                            demonstration=demo,
                            cf_dropped=int(not keep_val),
                            active=int(s.material_miracle_remaining_seconds > 0),
                            available=int(s.material_miracle_available),
                            expiry=int(0 < s.material_miracle_remaining_seconds <= 3.4),
                            opened=int(d["action"] == Action.MATERIAL_MIRACLE),
                            **{d["source"]: 1},
                        )
                    )
                    if keep_val:
                        buckets[key].add(c, s, x.rid, feat, mask, pi, y, demo)
        for trial, options in trials.items():
            if len(options) == 4:
                skill_pairs.append(
                    dict(
                        index=i,
                        split=x.axis,
                        seed=trial,
                        matched=len({v[0] for v in options.values()}) == 1,
                        outcomes={
                            k: dict(hit=h, completed=ok, opened=n)
                            for k, (_, h, ok, n) in options.items()
                        },
                    )
                )
        assert paired == Counter(
            {(a, j): 1 for a in ("mix", "control") for j in range(cfg["games"])}
        )
    assert buckets
    for key, table in buckets.items():
        side = key.split("/")[0]
        n = min(len(buckets[side + "/" + a]) for a in ("mix", "control"))
        totals[key].update(unique=len(table), selected=n)
        arrays = table.sample(n, terminal and side == "train")
        if "terminal" in arrays:
            totals[key]["terminal_observations"] = int(
                (arrays["terminal"] != arrays["mask"]).any(axis=1).sum()
            )
        totals[key]["selected_demonstrations"] = int(np.count_nonzero(arrays["demos"]))
        np.savez_compressed(dest / (key.replace("/", "-") + ".npz"), **arrays)
        del arrays
    for row in strata.values():
        row["rate"] = row["hit"] / row["games"]
    report = dict(
        config=cfg,
        shards=len(paths),
        summary=totals,
        strata=strata,
        excluded=excluded,
        timing=skill_pairs,
    )
    (dest / "coverage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--count", type=int)
    p.add_argument("--terminal", action="store_true")
    args = p.parse_args()
    compile_data(args.source, args.out, args.count, args.terminal)
