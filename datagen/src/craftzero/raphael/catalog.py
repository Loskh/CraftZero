from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from craftzero.raphael.conditions_data import rlvl_conditions_flag
from craftzero.sim.recipe import RecipeSpec

if TYPE_CHECKING:
    from craftzero.raphael.splits import CatalogSplit

_RLVL_RE = re.compile(
    r"RecipeLevel\s*\{\s*job_level:\s*(\d+),\s*max_progress:\s*(\d+),\s*max_quality:\s*(\d+),"
    r"\s*max_durability:\s*(\d+),\s*progress_div:\s*(\d+),\s*quality_div:\s*(\d+),"
    r"\s*progress_mod:\s*(\d+),\s*quality_mod:\s*(\d+)"
)
_RECIPE_RE = re.compile(
    r"(\d+)\s*=>\s*Recipe\s*\{[^}]*?job_id:\s*(\d+),\s*item_id:\s*(\d+),"
    r"\s*max_level_scaling:\s*(\d+),\s*recipe_level:\s*(\d+),"
    r"\s*progress_factor:\s*(\d+),\s*quality_factor:\s*(\d+),\s*durability_factor:\s*(\d+),"
    r".*?is_expert:\s*(true|false),\s*req_craftsmanship:\s*(\d+),\s*req_control:\s*(\d+)",
    re.DOTALL,
)
_MISSION_RE = re.compile(
    r"(\d+)\s*=>\s*StellarMission\s*\{\s*job_id:\s*(\d+),\s*stellar_steady_hand_charges:\s*(\d+)"
)
_LINK_RE = re.compile(r"(\d+)\s*=>\s*(\d+)")
_ITEM_COLL_RE = re.compile(
    r"(\d+)\s*=>\s*Item\s*\{[^}]*?always_collectable:\s*(true|false)",
    re.DOTALL,
)
_STR_ENTRY_RE = re.compile(r'(\d+)\s*=>\s*"((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True, slots=True)
class RecipeDisplayMeta:
    recipe_id: int
    item_id: int
    item_name_cn: str
    item_name_en: str
    mission_name_cn: str
    always_collectable: bool
    spec_label: str


def _unescape_rust_str(raw: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return chr(int(m.group(1), 16))

    s = re.sub(r"\\u\{([0-9a-fA-F]+)\}", _repl, raw)
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _clean_mission_name(name: str) -> str:
    return name.lstrip("\ue0be ").strip()


@dataclass(frozen=True, slots=True)
class RaphaelRlvl:
    job_level: int
    max_progress: int
    max_quality: int
    max_durability: int
    progress_div: int
    quality_div: int
    progress_mod: int
    quality_mod: int
    conditions_flag: int = 15


@dataclass(frozen=True, slots=True)
class RaphaelRecipeEntry:
    recipe_id: int
    job_id: int
    item_id: int
    max_level_scaling: int
    recipe_level: int
    progress_factor: int
    quality_factor: int
    durability_factor: int
    is_expert: bool
    req_craftsmanship: int
    req_control: int
    stellar_steady_hand_charges: int = 0
    is_cosmic: bool = False


class RaphaelCatalog:
    """Full FFXIV recipe & recipe-level catalog parsed from raphael-data."""

    def __init__(
        self,
        rlvls: list[RaphaelRlvl],
        level_adjust_table: list[int],
        recipes: dict[int, RaphaelRecipeEntry],
    ) -> None:
        self.rlvls = rlvls
        self.level_adjust_table = level_adjust_table
        self.recipes = recipes
        self._splits_cache: dict[tuple[float, float, int], CatalogSplit] = {}
        self._display_meta_cache: dict[str, dict[int, RecipeDisplayMeta]] = {}

    @classmethod
    def build_from_source(
        cls,
        raphael_dir: str | Path = "third_party/raphael-rs",
        cache_path: str | Path | None = "data/raphael_catalog.json",
    ) -> RaphaelCatalog:
        data_dir = Path(raphael_dir) / "raphael-data" / "data"
        if not data_dir.exists():
            raise FileNotFoundError(f"raphael-data directory not found: {data_dir}")

        rlvls_text = (data_dir / "rlvls.rs").read_text(encoding="utf-8")
        rlvls = [
            RaphaelRlvl(
                job_level=int(m.group(1)),
                max_progress=int(m.group(2)),
                max_quality=int(m.group(3)),
                max_durability=int(m.group(4)),
                progress_div=int(m.group(5)),
                quality_div=int(m.group(6)),
                progress_mod=int(m.group(7)),
                quality_mod=int(m.group(8)),
                conditions_flag=rlvl_conditions_flag(idx),
            )
            for idx, m in enumerate(_RLVL_RE.finditer(rlvls_text))
        ]

        lat_text = (data_dir / "level_adjust_table.rs").read_text(encoding="utf-8")
        level_adjust_table = [int(x) for x in re.findall(r"\b(\d+)\b", lat_text)]

        missions_text = (data_dir / "stellar_missions.rs").read_text(encoding="utf-8")
        mission_charges: dict[int, int] = {}
        for m in _MISSION_RE.finditer(missions_text):
            mission_charges[int(m.group(1))] = int(m.group(3))

        links_text = (data_dir / "recipe_to_stellar_mission_link.rs").read_text(encoding="utf-8")
        recipe_to_mission: dict[int, int] = {
            int(m.group(1)): int(m.group(2)) for m in _LINK_RE.finditer(links_text)
        }

        recipes_text = (data_dir / "recipes.rs").read_text(encoding="utf-8")
        recipes: dict[int, RaphaelRecipeEntry] = {}
        for m in _RECIPE_RE.finditer(recipes_text):
            rid = int(m.group(1))
            mid = recipe_to_mission.get(rid)
            charges = mission_charges.get(mid, 0) if mid is not None else 0
            recipes[rid] = RaphaelRecipeEntry(
                recipe_id=rid,
                job_id=int(m.group(2)),
                item_id=int(m.group(3)),
                max_level_scaling=int(m.group(4)),
                recipe_level=int(m.group(5)),
                progress_factor=int(m.group(6)),
                quality_factor=int(m.group(7)),
                durability_factor=int(m.group(8)),
                is_expert=(m.group(9) == "true"),
                req_craftsmanship=int(m.group(10)),
                req_control=int(m.group(11)),
                stellar_steady_hand_charges=charges,
                is_cosmic=(mid is not None),
            )

        cat = cls(rlvls=rlvls, level_adjust_table=level_adjust_table, recipes=recipes)
        if cache_path is not None:
            cat.save(cache_path)
        return cat

    def save(self, cache_path: str | Path) -> None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "rlvls": [asdict(r) for r in self.rlvls],
            "level_adjust_table": self.level_adjust_table,
            "recipes": [asdict(r) for r in self.recipes.values()],
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(
        cls,
        cache_path: str | Path = "data/raphael_catalog.json",
        raphael_dir: str | Path = "third_party/raphael-rs",
    ) -> RaphaelCatalog:
        from craftzero.paths import resolve_existing_path

        p = resolve_existing_path(cache_path)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            rlvls = [
                RaphaelRlvl(
                    job_level=int(r["job_level"]),
                    max_progress=int(r["max_progress"]),
                    max_quality=int(r["max_quality"]),
                    max_durability=int(r["max_durability"]),
                    progress_div=int(r["progress_div"]),
                    quality_div=int(r["quality_div"]),
                    progress_mod=int(r["progress_mod"]),
                    quality_mod=int(r["quality_mod"]),
                    conditions_flag=int(r.get("conditions_flag", rlvl_conditions_flag(idx))),
                )
                for idx, r in enumerate(raw["rlvls"])
            ]
            lat = [int(x) for x in raw["level_adjust_table"]]
            recipes = {int(r["recipe_id"]): RaphaelRecipeEntry(**r) for r in raw["recipes"]}
            return cls(rlvls=rlvls, level_adjust_table=lat, recipes=recipes)
        return cls.build_from_source(raphael_dir=raphael_dir, cache_path=cache_path)

    def to_recipe_spec(
        self,
        recipe_id: int,
        crafter_level: int = 100,
        *,
        conditions_flag_override: int | None = None,
        name_prefix: str = "raphael",
    ) -> RecipeSpec:
        entry = self.recipes[recipe_id]
        if entry.max_level_scaling != 0:
            eff_lv = min(entry.max_level_scaling, crafter_level)
            rlvl_idx = self.level_adjust_table[eff_lv]
            rec_rlvl = self.rlvls[rlvl_idx]
            max_dur = 80
        else:
            rlvl_idx = entry.recipe_level
            rec_rlvl = self.rlvls[rlvl_idx]
            max_dur = rec_rlvl.max_durability

        progress = (rec_rlvl.max_progress * entry.progress_factor) // 100
        quality = (rec_rlvl.max_quality * entry.quality_factor) // 100
        durability = (max_dur * entry.durability_factor) // 100

        if conditions_flag_override is not None:
            cond_flag = conditions_flag_override
        else:
            cond_flag = rec_rlvl.conditions_flag

        return RecipeSpec(
            name=f"{name_prefix}_{recipe_id}",
            rlvl=rlvl_idx,
            job_level=rec_rlvl.job_level,
            progress=max(1, progress),
            quality=max(0, quality),
            durability=max(10, durability),
            progress_divider=rec_rlvl.progress_div,
            quality_divider=rec_rlvl.quality_div,
            progress_modifier=rec_rlvl.progress_mod,
            quality_modifier=rec_rlvl.quality_mod,
            conditions_flag=cond_flag,
            is_expert=entry.is_expert,
            stellar_steady_hand_charges=entry.stellar_steady_hand_charges,
            recipe_id=recipe_id,
        )

    def load_display_metadata(
        self,
        raphael_dir: str | Path = "third_party/raphael-rs",
    ) -> dict[int, RecipeDisplayMeta]:
        """Load CN/EN item names, stellar mission names, always_collectable flags, and spec labels."""
        cache_key = str(raphael_dir)
        cached = self._display_meta_cache.get(cache_key)
        if cached is not None:
            return cached

        data_dir = Path(raphael_dir) / "raphael-data" / "data"
        items_collectable: dict[int, bool] = {}
        item_names_cn: dict[int, str] = {}
        item_names_en: dict[int, str] = {}
        recipe_to_mission: dict[int, int] = {}
        mission_names_cn: dict[int, str] = {}

        if data_dir.exists():
            items_p = data_dir / "items.rs"
            if items_p.exists():
                for m in _ITEM_COLL_RE.finditer(items_p.read_text(encoding="utf-8")):
                    items_collectable[int(m.group(1))] = m.group(2) == "true"

            cn_p = data_dir / "item_names_cn.rs"
            if cn_p.exists():
                for m in _STR_ENTRY_RE.finditer(cn_p.read_text(encoding="utf-8")):
                    item_names_cn[int(m.group(1))] = _unescape_rust_str(m.group(2))

            en_p = data_dir / "item_names_en.rs"
            if en_p.exists():
                for m in _STR_ENTRY_RE.finditer(en_p.read_text(encoding="utf-8")):
                    item_names_en[int(m.group(1))] = _unescape_rust_str(m.group(2))

            link_p = data_dir / "recipe_to_stellar_mission_link.rs"
            if link_p.exists():
                for m in _LINK_RE.finditer(link_p.read_text(encoding="utf-8")):
                    recipe_to_mission[int(m.group(1))] = int(m.group(2))

            mn_p = data_dir / "stellar_mission_names_cn.rs"
            if mn_p.exists():
                for m in _STR_ENTRY_RE.finditer(mn_p.read_text(encoding="utf-8")):
                    mission_names_cn[int(m.group(1))] = _clean_mission_name(
                        _unescape_rust_str(m.group(2))
                    )

        out: dict[int, RecipeDisplayMeta] = {}
        for rid, entry in self.recipes.items():
            iid = entry.item_id
            name_cn = item_names_cn.get(iid) or item_names_en.get(iid) or f"配方#{rid}"
            name_en = item_names_en.get(iid) or f"Recipe#{rid}"
            mid = recipe_to_mission.get(rid)
            mname_cn = mission_names_cn.get(mid, "") if mid is not None else ""
            coll = items_collectable.get(iid, False)
            try:
                spec = self.to_recipe_spec(rid)
                spec_label = f"{spec.durability}/{spec.progress}/{spec.quality}"
                if spec.stellar_steady_hand_charges > 0:
                    spec_label += f"·稳手{spec.stellar_steady_hand_charges}"
            except Exception:
                spec_label = ""
            out[rid] = RecipeDisplayMeta(
                recipe_id=rid,
                item_id=iid,
                item_name_cn=name_cn,
                item_name_en=name_en,
                mission_name_cn=mname_cn,
                always_collectable=coll,
                spec_label=spec_label,
            )

        self._display_meta_cache[cache_key] = out
        return out

    def query_recipes(
        self,
        *,
        min_job_level: int = 50,
        max_job_level: int = 100,
        is_expert: bool | None = None,
        has_quality: bool = True,
        exclude_level_scaled: bool = True,
    ) -> list[int]:
        out: list[int] = []
        for rid, e in self.recipes.items():
            if exclude_level_scaled and e.max_level_scaling != 0:
                continue
            if e.recipe_level >= len(self.rlvls):
                continue
            jlv = self.rlvls[e.recipe_level].job_level
            if not (min_job_level <= jlv <= max_job_level):
                continue
            if is_expert is not None and e.is_expert != is_expert:
                continue
            if has_quality and e.quality_factor <= 0:
                continue
            out.append(rid)
        return out

    def get_split(
        self,
        seed: int = 2026,
        *,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> CatalogSplit:
        key = (val_ratio, test_ratio, seed)
        if key not in self._splits_cache:
            from craftzero.raphael.splits import CatalogSplit

            self._splits_cache[key] = CatalogSplit.build(
                self,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
        return self._splits_cache[key]
