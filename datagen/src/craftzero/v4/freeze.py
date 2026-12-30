"""Independent integrity checks for V2. No policy is loaded when freezing a suite."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from craftzero.pipeline import era_gear as gear
from craftzero.pipeline.artifacts import digest, load, save, sources, version
from craftzero.pipeline.evaluation import benchmark_case
from craftzero.v4 import coverage, sampling

LOCK = Path("data/benchmarks/v2_manifest.json")
HARD = Path("data/benchmarks/test_hard_v1.json")


def partition_hash(partitions):
    # Recipe membership has a stable identity independent of code-only revisions.
    return digest({k: v for k, v in partitions.items() if k != "version"})


def scenario_partition(folder):
    """Bind an ExIt run to the recipe split, independent of seed or sample count."""
    partitions = load(folder / "split.json")
    if digest(partitions) != load(folder / "manifest.json")["split"]:
        raise ValueError("Changed scenario split")
    return partition_hash(partitions)


def check_lock(meta, partitions):
    lock = load(LOCK)
    if (
        meta.get("freeze") != digest(lock)
        or lock["partition"] != partition_hash(partitions)
        or meta["manifests"] != lock["manifests"]
        or meta["sizes"] != lock["sizes"]
    ):
        raise ValueError("V2 does not match the frozen split or templates")


def signature(row):
    """Game input independent of recipe names, clone IDs, panel labels and file metadata."""
    spec = row["ctx"]["recipe"]
    anon = {
        k: v
        for k, v in spec.items()
        if k not in ("name", "recipe_id", "condition_note", "condition_source", "condition_samples")
    }
    return digest([dict(row["ctx"], recipe=anon), row["miracle"]])


def audit(data, sets, seen_v1):
    groups = data["groups"]
    original = load(coverage.V1_MANIFEST)
    before = sampling.split()["groups"]
    for gid, g in before.items():
        current = groups[gid]
        if g["side"] != "train" and g != current:
            raise ValueError(f"Moved V1 holdout {gid}")
        if current["ids"] != g["ids"] or current["usable"] != g["usable"]:
            raise ValueError(f"Split a numerical signature {gid}")
    if groups.keys() != before.keys():
        raise ValueError("Changed recipe coverage")
    for name in ("val", "test", "val_eye", "test_eye"):
        n = original["sizes"][name]
        if digest(sets[name][:n]) != original["manifests"][name]:
            raise ValueError(f"Changed V1 {name} baseline")
        if name.endswith("_eye") and len(sets[name]) != n:
            raise ValueError("Changed Eye coverage")
    hard = load(HARD)
    if sets["test_hard"][: len(hard)] != hard:
        raise ValueError("Changed V1 Hard baseline")
    train_groups = {x["group"] for x in sets["train"]}
    by_rid = {i: k for k, g in groups.items() for i in g["ids"]}
    for c in load("data/val7x_cases.json"):
        if groups[by_rid[c["rid"]]]["side"] != "history":
            raise ValueError("Historical benchmark exposure")
    anchors = {}
    records = {}
    equipment = {}
    contexts = {}
    for name, rows in sets.items():
        if len({x["label"] for x in rows}) != len(rows):
            raise ValueError(f"Repeated label in {name}")
        evidence = equipment[name] = set()
        inputs = contexts[name] = set()
        expanded = []
        for i, x in enumerate(rows):
            g = groups[x["group"]]
            if x["rid"] not in g["usable"] or (x["axis"] == "train") != (name == "train"):
                raise ValueError(f"Wrong membership for {x['label']}")
            side = name.split("_", 1)[0]
            if x["axis"] == "gear":
                if x["group"] not in train_groups:
                    raise ValueError("Gear controls require a seen recipe")
                side = "train"
            if name == "test" and x["axis"] == "era" and g["side"] == "history":
                side = "history"
            if g["side"] != side:
                raise ValueError(f"Leaked recipe {x['rid']} into {name}")
            if name != "test_hard" or i >= len(hard):
                sampling.verify_case(x)
            if "era" in x and name != "train":
                if (x["group"] in seen_v1) != x["v1_train_group"]:
                    raise ValueError("Incorrect V1 exposure marker")
            if "reference_id" in x:
                key = str(x["rid"])
                if key in anchors:
                    raise ValueError(f"Repeated reference {key}")
                anchors[key] = dict(
                    panel=name,
                    label=x["label"],
                    group=x["group"],
                    v1_side=before[x["group"]]["side"],
                    v1_train_group=x["group"] in seen_v1,
                    level=x["era"],
                    expert=x["expert"],
                    profile=x["gear"],
                    target=x["target_quality"],
                    goal=x["goal"],
                    duty=x["reference_duty"],
                )
            c = benchmark_case(x, sampling.context(x))
            if "ctx" in x and digest(c) != digest(x):
                raise ValueError(f"Context mismatch for {x['label']}")
            inputs.add(signature(c))
            evidence.add((x["group"], coverage.statkey(x)))
            expanded.append(c)
        if name != "train" and len(inputs) != len(rows):
            raise ValueError(f"Duplicate inference inputs within {name}")
        records[name] = dict(
            contexts=digest(expanded),
            distinct_inputs=len(inputs),
            groups=len({r["group"] for r in rows}),
            axes=Counter(r["axis"] for r in rows),
            same_level=Counter(str(x["era"]) for x in rows if "era" in x),
            era_expert=Counter(str(x["era"]) for x in rows if "era" in x and x["expert"]),
            v1_train_rows=sum(r["group"] in seen_v1 for r in rows),
        )
    if set(anchors) != set(map(str, gear.RECIPES)):
        raise ValueError("Not all historical reference configurations have a home")
    overlaps = []
    for a, b in combinations(sets, 2):
        same = contexts[a] & contexts[b]
        shared = equipment[a] & equipment[b]
        if (same or shared) and {a, b} != {"test", "test_hard"}:
            raise ValueError(
                f"Input or group/outfit leak between {a} and {b}: {len(same)}, {len(shared)}"
            )
        if same or shared:
            overlaps.append(
                dict(panels=[a, b], same_input=len(same), same_group_outfit=len(shared))
            )
    # Hard is a separate matched view. All members of a tier have the same stats.
    outfits = defaultdict(list)
    for row in sets["test_hard"]:
        outfits[row["outfit"]].append(row)
    for key, rows in outfits.items():
        if len({coverage.statkey(x) for x in rows}) != 1 or len({x["group"] for x in rows}) != len(
            rows
        ):
            raise ValueError(f"Unmatched outfit {key}")
    return dict(
        dataset="v2",
        seed=coverage.SEED,
        config=digest(coverage.PLAN),
        v1_manifest=digest(original),
        inputs=digest(gear.TABLE),
        val_7x=digest(load("data/val7x_cases.json")),
        partition=partition_hash(data),
        promoted=data["promoted"],
        counts=data["counts"],
        sizes={k: len(v) for k, v in sets.items()},
        manifests={k: digest(v) for k, v in sets.items()},
        panels=records,
        anchors=anchors,
        overlaps=overlaps,
        hard_outfits={k: len(v) for k, v in outfits.items()},
    )


def materialize(folder, *, freeze_to=None):
    split, sets, known = coverage.build()
    checks = audit(split, sets, known)
    if freeze_to is not None:
        save(freeze_to, checks, frozen=True)
        return checks
    if digest(checks) != digest(load(LOCK)):
        raise ValueError("Inputs differ from the committed V2 manifest")
    train = sets["train"]
    meta = dict(
        version=version(),
        sources=sources(),
        dataset="v2",
        freeze=digest(checks),
        seed=coverage.SEED,
        split=digest(split),
        sizes=checks["sizes"],
        manifests=checks["manifests"],
        base={k: v["axes"] for k, v in checks["panels"].items()},
        missing_tiers=len(split["missing_tiers"]),
        completion_only=len(split["completion_only"]),
        training={
            k: Counter(str(x[k]) for x in train)
            for k in ("gear_type", "bucket", "food", "goal", "band", "meal", "potion")
        },
        specialist=sum(x["stats"]["specialist"] for x in train),
        shifted=sum(bool(x["shift"]) for x in train),
    )
    check_lock(meta, split)
    if (folder / "manifest.json").exists() and digest(load(folder / "manifest.json")) != digest(
        meta
    ):
        raise ValueError("Refusing to replace existing dataset")
    save(folder / "split.json", split, frozen=True)
    for name, rows in sets.items():
        save(folder / f"{name}.json", rows, frozen=True)
    save(folder / "manifest.json", meta, frozen=True)
    return meta
