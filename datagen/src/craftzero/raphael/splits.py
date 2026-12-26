from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from craftzero.sim.constants import LEVEL_TABLE

if TYPE_CHECKING:
    from craftzero.raphael.catalog import RaphaelCatalog

RecipeSignature = tuple[int, bool, int, int, int, int, int, int, int, bool, bool, int]


def recipe_signature(catalog: RaphaelCatalog, recipe_id: int) -> RecipeSignature:
    """Canonical numerical signature so 8-job clones and identical recipes never leak across splits."""
    spec = catalog.to_recipe_spec(recipe_id)
    entry = catalog.recipes[recipe_id]
    at_or_above_rlvl = LEVEL_TABLE.get(spec.job_level, spec.job_level) <= spec.rlvl
    return (
        spec.job_level,
        at_or_above_rlvl,
        spec.progress,
        spec.quality,
        spec.durability,
        spec.progress_divider,
        spec.quality_divider,
        spec.progress_modifier,
        spec.quality_modifier,
        entry.is_expert,
        entry.is_cosmic,
        entry.stellar_steady_hand_charges,
    )


def _job_level_band(job_level: int) -> str:
    if job_level < 70:
        return "lv50_69"
    if job_level < 90:
        return "lv70_89"
    if job_level < 100:
        return "lv90_99"
    return "lv100"


@dataclass(frozen=True)
class CatalogSplit:
    """Deterministic stratified train / val / test split grouped by recipe_signature."""

    seed: int
    val_ratio: float
    test_ratio: float
    train_ids: tuple[int, ...]
    val_ids: tuple[int, ...]
    test_ids: tuple[int, ...]
    train_id_set: frozenset[int]
    val_id_set: frozenset[int]
    test_id_set: frozenset[int]
    train_sigs: frozenset[RecipeSignature]
    val_sigs: frozenset[RecipeSignature]
    test_sigs: frozenset[RecipeSignature]
    recipe_to_split: dict[int, str]
    _catalog: RaphaelCatalog

    @classmethod
    def build(
        cls,
        catalog: RaphaelCatalog,
        *,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 2026,
    ) -> CatalogSplit:
        if val_ratio <= 0.0 or test_ratio <= 0.0 or (val_ratio + test_ratio) >= 1.0:
            raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}")

        all_ids = catalog.query_recipes(min_job_level=50, max_job_level=100)
        sig_to_rids: dict[RecipeSignature, list[int]] = {}
        sig_to_bucket: dict[RecipeSignature, tuple[str, bool, bool]] = {}

        for rid in all_ids:
            sig = recipe_signature(catalog, rid)
            sig_to_rids.setdefault(sig, []).append(rid)
            if sig not in sig_to_bucket:
                entry = catalog.recipes[rid]
                jlv = catalog.rlvls[entry.recipe_level].job_level
                sig_to_bucket[sig] = (
                    _job_level_band(jlv),
                    entry.is_expert,
                    entry.stellar_steady_hand_charges > 0,
                )

        buckets: dict[tuple[str, bool, bool], list[RecipeSignature]] = {}
        for sig, b in sig_to_bucket.items():
            buckets.setdefault(b, []).append(sig)

        train_sigs: set[RecipeSignature] = set()
        val_sigs: set[RecipeSignature] = set()
        test_sigs: set[RecipeSignature] = set()

        for _, sigs in sorted(buckets.items()):
            sigs_sorted = sorted(
                sigs,
                key=lambda s: hashlib.sha256(f"{seed}:{s!r}".encode()).hexdigest(),
            )
            n = len(sigs_sorted)
            if n >= 3:
                n_test = max(1, round(n * test_ratio))
                n_val = max(1, round(n * val_ratio))
                if n - n_test - n_val < 1:
                    n_test = 1
                    n_val = 1
                test_sigs.update(sigs_sorted[:n_test])
                val_sigs.update(sigs_sorted[n_test : n_test + n_val])
                train_sigs.update(sigs_sorted[n_test + n_val :])
            elif n == 2:
                test_sigs.add(sigs_sorted[0])
                train_sigs.add(sigs_sorted[1])
            else:
                train_sigs.add(sigs_sorted[0])

        train_ids_list: list[int] = []
        val_ids_list: list[int] = []
        test_ids_list: list[int] = []
        recipe_to_split: dict[int, str] = {}

        for sig, rids in sig_to_rids.items():
            if sig in test_sigs:
                target = test_ids_list
                sp = "test"
            elif sig in val_sigs:
                target = val_ids_list
                sp = "val"
            else:
                target = train_ids_list
                sp = "train"
            for rid in rids:
                target.append(rid)
                recipe_to_split[rid] = sp

        train_ids_list.sort()
        val_ids_list.sort()
        test_ids_list.sort()

        split = cls(
            seed=seed,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            train_ids=tuple(train_ids_list),
            val_ids=tuple(val_ids_list),
            test_ids=tuple(test_ids_list),
            train_id_set=frozenset(train_ids_list),
            val_id_set=frozenset(val_ids_list),
            test_id_set=frozenset(test_ids_list),
            train_sigs=frozenset(train_sigs),
            val_sigs=frozenset(val_sigs),
            test_sigs=frozenset(test_sigs),
            recipe_to_split=recipe_to_split,
            _catalog=catalog,
        )
        split.assert_disjoint()
        return split

    def split_of(self, recipe_id: int) -> str:
        if recipe_id not in self.recipe_to_split:
            raise KeyError(f"recipe_id={recipe_id} is not in Lv50-100 split catalog")
        return self.recipe_to_split[recipe_id]

    def ids_for(self, split_name: str) -> tuple[int, ...]:
        if split_name == "train":
            return self.train_ids
        if split_name == "val":
            return self.val_ids
        if split_name == "test":
            return self.test_ids
        raise ValueError(f"Unknown split_name '{split_name}'; expected 'train', 'val', or 'test'")

    def query(
        self,
        split_name: str,
        *,
        min_job_level: int = 50,
        max_job_level: int = 100,
        is_expert: bool | None = None,
        is_cosmic: bool | None = None,
        has_ssh: bool | None = None,
        min_rlvl: int = 0,
        max_durability: int | None = None,
    ) -> list[int]:
        out: list[int] = []
        for rid in self.ids_for(split_name):
            entry = self._catalog.recipes[rid]
            jlv = self._catalog.rlvls[entry.recipe_level].job_level
            if not (min_job_level <= jlv <= max_job_level):
                continue
            if is_expert is not None and entry.is_expert != is_expert:
                continue
            if is_cosmic is not None and entry.is_cosmic != is_cosmic:
                continue
            if has_ssh is not None and (entry.stellar_steady_hand_charges > 0) != has_ssh:
                continue
            if entry.recipe_level < min_rlvl:
                continue
            if max_durability is not None:
                spec = self._catalog.to_recipe_spec(rid)
                if spec.durability > max_durability:
                    continue
            out.append(rid)
        return out

    def assert_disjoint(self) -> None:
        if (
            (self.train_id_set & self.val_id_set)
            or (self.train_id_set & self.test_id_set)
            or (self.val_id_set & self.test_id_set)
        ):
            raise AssertionError("train/val/test recipe_id sets overlap")
        if (
            (self.train_sigs & self.val_sigs)
            or (self.train_sigs & self.test_sigs)
            or (self.val_sigs & self.test_sigs)
        ):
            raise AssertionError("train/val/test recipe_signature sets overlap")
