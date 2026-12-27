"""Refresh the shared inference / training recipe snapshot from XIVAPI v2."""

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://v2.xivapi.com/api"
LEVEL = dict(job_level="ClassJobLevel", max_progress="Difficulty", max_quality="Quality",
             max_durability="Durability", progress_div="ProgressDivider", quality_div="QualityDivider",
             progress_mod="ProgressModifier", quality_mod="QualityModifier", conditions_flag="ConditionsFlag")
RECIPE = dict(job_id="CraftType@as(raw)", item_id="ItemResult@as(raw)",
              max_level_scaling="MaxAdjustableJobLevel@as(raw)", recipe_level="RecipeLevelTable@as(raw)",
              progress_factor="DifficultyFactor", quality_factor="QualityFactor",
              durability_factor="DurabilityFactor", is_expert="IsExpert",
              req_craftsmanship="RequiredCraftsmanship", req_control="RequiredControl")
MISSION = ["ClassJobCategory@as(raw)", "WKSMissionRecipe.Recipe@as(raw)",
           "MissionToDo[].TemporaryAction@as(raw)", "MissionToDo[].TemporaryActionCount@as(raw)"]


class Source:
    def __init__(self, version=None):
        self.version = version
        self.schema = None

    def rows(self, sheet, fields):
        after = 0
        while True:
            params = dict(fields=",".join(fields), after=after, limit=500)
            if self.version:
                params["version"] = self.version
            if self.schema:
                params["schema"] = self.schema
            url = f"{API}/sheet/{sheet}?" + urllib.parse.urlencode(params)
            request = urllib.request.Request(url, headers={"User-Agent": "CraftZero/catalog-gen"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=40) as response:
                        page = json.load(response)
                    break
                except urllib.error.URLError:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
            if self.version and self.version != page["version"]:
                raise ValueError("Game version changed during export")
            if self.schema and self.schema != page["schema"]:
                raise ValueError("Sheet schema changed during export")
            self.version, self.schema = page["version"], page["schema"]
            if not page["rows"]:
                return
            for row in page["rows"]:
                if row["row_id"] <= after:
                    raise ValueError(f"Duplicate or unordered row in {sheet}")
                after = row["row_id"]
                yield after, row["fields"]


def snapshot(source):
    levels = [{key: 0 for key in LEVEL}]
    for index, fields in source.rows("RecipeLevelTable", LEVEL.values()):
        if index != len(levels):
            raise ValueError(f"Noncontiguous recipe level at {index}")
        levels.append({k: fields[v] for k, v in LEVEL.items()})
    adjust = [0]
    for index, fields in source.rows("GathererCrafterLvAdjustTable", ["RecipeLevel@as(raw)"]):
        rlvl = fields["RecipeLevel@as(raw)"]
        if index != len(adjust) or not 0 <= rlvl < len(levels):
            raise ValueError(f"Invalid adjustment row {index}")
        adjust.append(rlvl)

    cosmic = {}
    for _, fields in source.rows("WKSMissionUnit", MISSION):
        if not any(9 <= n <= 16 for n in fields["ClassJobCategory@as(raw)"]):
            continue
        action = fields["MissionToDo"][0]["fields"]
        charges = action["TemporaryActionCount@as(raw)"] if action["TemporaryAction@as(raw)"] == 46843 else 0
        for rid in fields["WKSMissionRecipe"]["fields"]["Recipe@as(raw)"]:
            if rid:
                if rid in cosmic and cosmic[rid] != charges:
                    raise ValueError(f"Conflicting mission charges for recipe {rid}")
                cosmic[rid] = charges

    recipes = []
    for rid, fields in source.rows("Recipe", RECIPE.values()):
        if not fields["ItemResult@as(raw)"]:
            continue
        recipe = {k: fields[v] for k, v in RECIPE.items()}
        if not 0 <= recipe["recipe_level"] < len(levels) or not 0 <= recipe["max_level_scaling"] < len(adjust):
            raise ValueError(f"Invalid level for recipe {rid}")
        recipes.append(dict(recipe_id=rid, **recipe, stellar_steady_hand_charges=cosmic.get(rid, 0),
                            is_cosmic=rid in cosmic))
    if not recipes or not cosmic or len(adjust) < 2:
        raise ValueError("Missing required sheet data")
    return dict(rlvls=levels, level_adjust_table=adjust, recipes=recipes,
                source=dict(api=API, version=source.version, schema=source.schema))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="XIVAPI game version key, defaults to latest")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = snapshot(Source(args.version))
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(args.output)
    print(data["source"], len(data["recipes"]), "recipes")


if __name__ == "__main__":
    main()
