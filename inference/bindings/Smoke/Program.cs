using CraftZero;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;

static void Check(bool ok, string message)
{
    if (!ok) throw new Exception(message);
}

static void Invalid(Action call)
{
    try { call(); }
    catch (InvalidOperationException) { return; }
    throw new Exception("Invalid call succeeded");
}

if (args.Length is < 1 or > 2 || args[0].StartsWith("--", StringComparison.Ordinal))
{
    Console.Error.WriteLine("Usage: Smoke <weights> [catalog]");
    Environment.ExitCode = 2;
    return;
}

Check(Marshal.SizeOf<CzRequest>() == 136 && Marshal.SizeOf<CzAdvice>() == 24, "ABI size");
Invalid(() => new Inference("不存在.safetensors").Dispose());
using var engine = new Inference(args[0], args.Length > 1 ? args[1] : null);
Invalid(() => engine.AdviseJson("{"));
Invalid(() => engine.LookupJson("{}"));
if (args.Length > 1)
{
    var row = JsonNode.Parse(engine.LookupJson("""{"recipe_id":37391,"level":100}"""))!["matches"]![0]!;
    Check(row["is_cosmic"]!.GetValue<bool>() && (int)row["stellar_steady_hand_charges"]! == 0, "Cosmic mapping");
}
var req = CzRequest.Create();
req.CraftId = 42;
req.Sims = 8;
req.Source = 1;
req.Stats = new CzStats { Craftsmanship = 5000, Control = 4500, MaxCp = 60, Level = 100, Manipulation = 1 };
req.State = new CzState { Step = 1, Cp = 60, Durability = 40 };
req.Recipe = new CzRecipe {
    RecipeId = 999999, RecipeLevel = 744, ConditionsFlag = 995, JobLevel = 100, IsExpert = 1,
    MaxQuality = 4000, MaxProgress = 5000, MaxDurability = 40,
    QualityModifier = 100, ProgressModifier = 100, ProgressDivider = 180, QualityDivider = 180
};
var first = engine.Advise(req);
Check(first.Action >= 0 && first.Action < 38 && first.CacheHit == 0 && first.Terminal == 0, "First advice");
var json = """
    {"schema_version":4,"state_source":"preview","sims":8,
    "recipe":{"recipe_id":999999,"rlvl":744,"conditions_flag":995,"is_expert":true,"is_cosmic":false,
    "progress":5000,"quality":4000,"durability":40,"progress_divider":180,"progress_modifier":100,
    "quality_divider":180,"quality_modifier":100},
    "stats":{"craftsmanship":5000,"control":4500,"cp":60},
    "state":{"step":1,"durability":40,"cp":60}}
    """;
var second = JsonNode.Parse(engine.AdviseJson(json))!;
Check((bool)second["meta"]!["cache_hit"]!, "Struct and JSON must reuse the same scenario");
Check((int)second["meta"]!["recipe_id"]! == 999999, "Uncatalogued recipe");
Invalid(() => engine.AdviseJson(json.Replace("\"is_cosmic\":false,", "")));
req.State.Condition = 255;
Invalid(() => engine.Advise(req));
req.State.Condition = 0;
req.State.Progress = req.Recipe.MaxProgress;
var done = engine.Advise(req);
Check(done.Terminal == 1 && done.CanFinish == 1 && done.Action == -1, "Terminal state");
Check((string)JsonNode.Parse(engine.InfoJson())!["status"]! == "ok", "Info status");
Invalid(() => Inference.FromOptionsJson("""{"model":"x","unknown":1}""").Dispose());
var options = new JsonObject { ["model"] = args[0], ["table_free"] = true };
using (var tableFree = Inference.FromOptionsJson(options.ToJsonString()))
{
    var info = JsonNode.Parse(tableFree.InfoJson())!;
    Check((bool)info["options"]!["table_free"]!, "Table-free option");
    var advice = JsonNode.Parse(tableFree.AdviseJson(json))!;
    Check(JsonNode.DeepEquals(second["meta"]!["base_progress"], advice["meta"]!["base_progress"]), "Table-free recipe");
    Check(JsonNode.DeepEquals(second["meta"]!["base_quality"], advice["meta"]!["base_quality"]), "Table-free recipe");
}
Console.WriteLine($"OK, first action {first.Action}, {first.SimsExecuted} simulations");
