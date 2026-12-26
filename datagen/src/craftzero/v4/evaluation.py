"""Identity checks shared by the arena and validation reports."""

import hashlib
import json
from dataclasses import asdict

from craftzero.sim.conditions import VERSION
from craftzero.v4.panels import group, mechanism

DEFAULT_BUDGET = 64


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scenario(case, ctx, env):
    return dict(
        case=asdict(case),
        ctx=asdict(ctx),
        environment=asdict(env.recipe),
        group=group(case.rid),
        mechanism=mechanism(case.rid),
        rules=VERSION,
    )


def expected_scenario(case):
    # Stored tuples and enum values use their JSON representation.
    return json.loads(json.dumps(scenario(case, *case.contexts())))


def matches(record, expected, method, budget, sha256, seeds):
    return (
        record.get("sha256") == sha256
        and record.get("method") == method
        and record.get("budget") == (0 if method == "net" else budget)
        and all(record.get(k) == v for k, v in expected.items())
        and sorted(row["seed"] for row in record["rows"]) == list(seeds)
    )
