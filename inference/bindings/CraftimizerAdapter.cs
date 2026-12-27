using System;
using Craftimizer.Simulator;
using Craftimizer.Simulator.Actions;

namespace CraftZero;

// Compile alongside CraftZero.cs in Craftimizer. The caller supplies the resolved
// RecipeData.Table.RowId and mission metadata, which SimulationState doesn't carry.
public static class CraftimizerAdapter
{
    private static readonly ActionType?[] Actions =
    [
        ActionType.BasicSynthesis, ActionType.CarefulSynthesis, ActionType.RapidSynthesis,
        ActionType.Groundwork, ActionType.PrudentSynthesis, ActionType.IntensiveSynthesis,
        ActionType.BasicTouch, ActionType.StandardTouch, ActionType.AdvancedTouch,
        ActionType.HastyTouch, ActionType.DaringTouch, ActionType.ByregotsBlessing,
        ActionType.PreciseTouch, ActionType.PrudentTouch, ActionType.PreparatoryTouch,
        ActionType.TrainedFinesse, ActionType.RefinedTouch, ActionType.DelicateSynthesis,
        ActionType.MuscleMemory, ActionType.Reflect, ActionType.MastersMend,
        ActionType.ImmaculateMend, ActionType.Manipulation, ActionType.TricksOfTheTrade,
        ActionType.WasteNot, ActionType.WasteNot2, ActionType.Veneration,
        ActionType.Innovation, ActionType.GreatStrides, ActionType.FinalAppraisal,
        ActionType.TrainedPerfection, ActionType.Observe, ActionType.HeartAndSoul,
        ActionType.CarefulObservation, ActionType.QuickInnovation,
        null, // Stellar Steady Hand
        ActionType.TrainedEye,
        null, // Material Miracle
    ];

    public static ActionType? ToAction(int id) =>
        (uint)id < Actions.Length ? Actions[id] : null;

    private static byte Flag(bool value) => value ? (byte)1 : (byte)0;

    public static CzRequest CreateRequest(in SimulationState state, uint recipeId,
        uint resolvedLevelRowId, bool isCosmic, ulong craftId, ActionType? observed = null)
    {
        var s = state.Input.Stats;
        var r = state.Input.Recipe;
        var e = state.ActiveEffects;
        var a = state.ActionStates;
        var req = CzRequest.Create();
        req.CraftId = craftId;
        req.StartingQuality = state.Input.StartingQuality;
        req.TargetQuality = r.CollectableTargetQuality ?? -1;
        req.ObservedAction = observed.HasValue ? Array.IndexOf(Actions, observed) : -1;
        req.Recipe = new CzRecipe
        {
            RecipeId = recipeId, RecipeLevel = checked((int)resolvedLevelRowId),
            JobLevel = checked((byte)r.ClassJobLevel), ConditionsFlag = r.ConditionsFlag,
            IsExpert = Flag(r.IsExpert), IsCosmic = Flag(isCosmic),
            MaxDurability = r.MaxDurability, MaxQuality = r.MaxQuality, MaxProgress = r.MaxProgress,
            QualityDivider = r.QualityDivider, QualityModifier = r.QualityModifier,
            ProgressDivider = r.ProgressDivider, ProgressModifier = r.ProgressModifier,
        };
        req.Stats = new CzStats
        {
            Craftsmanship = s.Craftsmanship, Control = s.Control, MaxCp = s.CP,
            Level = checked((byte)s.Level), Manipulation = Flag(s.CanUseManipulation),
            Specialist = Flag(s.IsSpecialist), SplendorousBuff = Flag(s.HasSplendorousBuff),
        };
        req.State = new CzState
        {
            Step = state.StepCount, Progress = state.Progress, Quality = state.Quality,
            Durability = state.Durability, Cp = state.CP, Condition = (byte)state.Condition,
            InnerQuiet = e.InnerQuiet, MuscleMemory = e.MuscleMemory, WasteNot = Math.Max(e.WasteNot, e.WasteNot2),
            Veneration = e.Veneration, Innovation = e.Innovation, GreatStrides = e.GreatStrides,
            Manipulation = e.Manipulation, FinalAppraisal = e.FinalAppraisal,
            ExpedienceActive = Flag(e.Expedience > 0), TrainedPerfectionActive = Flag(e.TrainedPerfection),
            TrainedPerfectionUsed = Flag(a.UsedTrainedPerfection), HeartAndSoulActive = Flag(e.HeartAndSoul),
            HeartAndSoulUsed = Flag(a.UsedHeartAndSoul), QuickInnovationUsed = Flag(a.UsedQuickInnovation),
            CarefulObsUsed = a.CarefulObservationCount,
            Combo = a.Combo switch
            {
                ActionProc.UsedBasicTouch => 1,
                ActionProc.AdvancedTouch when observed == ActionType.Observe => 3,
                ActionProc.AdvancedTouch => 2,
                _ => 0,
            },
        };
        return req;
    }
}
