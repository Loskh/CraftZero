import unittest

from craftzero.catalog_gen import LEVEL, RECIPE, snapshot


class ExampleSource:
    version = "fixture"
    schema = "fixture"

    def rows(self, name, fields):
        if name == "RecipeLevelTable":
            yield 1, {**dict.fromkeys(LEVEL.values(), 100), "ConditionsFlag": 995}
        elif name == "GathererCrafterLvAdjustTable":
            yield 1, {"RecipeLevel@as(raw)": 1}
        elif name == "WKSMissionUnit":
            for rid, action, count in [(20, 0, 0), (30, 46843, 3)]:
                yield rid, {
                    "ClassJobCategory@as(raw)": [9, 0],
                    "MissionToDo": [{"fields": {"TemporaryAction@as(raw)": action,
                                                "TemporaryActionCount@as(raw)": count}}],
                    "WKSMissionRecipe": {"fields": {"Recipe@as(raw)": [rid, 0]}},
                }
        elif name == "Recipe":
            for rid in (10, 20, 30, 40):
                yield rid, {**dict.fromkeys(RECIPE.values(), 1), "ItemResult@as(raw)": rid if rid < 40 else 0,
                            "IsExpert": False}
        else:
            raise AssertionError(name)


class CatalogTests(unittest.TestCase):
    def test_snapshot_retains_indices_conditions_and_mission_membership(self):
        data = snapshot(ExampleSource())
        self.assertEqual(data["level_adjust_table"], [0, 1])
        self.assertEqual(data["rlvls"][1]["conditions_flag"], 995)
        self.assertEqual(data["source"]["version"], "fixture")
        self.assertEqual(
            [(r["recipe_id"], r["is_cosmic"], r["stellar_steady_hand_charges"]) for r in data["recipes"]],
            [(10, False, 0), (20, True, 0), (30, True, 3)],
        )
