import fs from "node:fs";
import { createRequire } from "node:module";
import * as tc from "@ffxiv-teamcraft/simulator";

const require = createRequire(import.meta.url);
const { StellarSteadyHand } = require("@ffxiv-teamcraft/simulator/lib/model/actions/buff/stellar-steady-hand.js");

const ACTION_MAP = {
  BasicSynthesis: tc.BasicSynthesis,
  CarefulSynthesis: tc.CarefulSynthesis,
  RapidSynthesis: tc.RapidSynthesis,
  Groundwork: tc.Groundwork,
  PrudentSynthesis: tc.PrudentSynthesis,
  IntensiveSynthesis: tc.IntensiveSynthesis,
  BasicTouch: tc.BasicTouch,
  StandardTouch: tc.StandardTouch,
  AdvancedTouch: tc.AdvancedTouch,
  HastyTouch: tc.HastyTouch,
  DaringTouch: tc.DaringTouch,
  ByregotsBlessing: tc.ByregotsBlessing,
  PreciseTouch: tc.PreciseTouch,
  PrudentTouch: tc.PrudentTouch,
  PreparatoryTouch: tc.PreparatoryTouch,
  TrainedFinesse: tc.TrainedFinesse,
  RefinedTouch: tc.RefinedTouch,
  DelicateSynthesis: tc.DelicateSynthesis,
  MuscleMemory: tc.MuscleMemory,
  Reflect: tc.Reflect,
  MastersMend: tc.MastersMend,
  ImmaculateMend: tc.ImmaculateMend,
  Manipulation: tc.Manipulation,
  TricksOfTheTrade: tc.TricksOfTheTrade,
  WasteNot: tc.WasteNot,
  WasteNotII: tc.WasteNotII,
  Veneration: tc.Veneration,
  Innovation: tc.Innovation,
  GreatStrides: tc.GreatStrides,
  FinalAppraisal: tc.FinalAppraisal,
  TrainedPerfection: tc.TrainedPerfection,
  Observe: tc.Observe,
  HeartAndSoul: tc.HeartAndSoul,
  CarefulObservation: tc.CarefulObservation,
  QuickInnovation: tc.QuickInnovation,
  StellarSteadyHand: StellarSteadyHand,
  TrainedEye: tc.TrainedEye,
};

// CraftZero Condition enum (0..10) -> Teamcraft StepState enum (1..11)
const COND_TO_STEP_STATE = {
  0: tc.StepState.NORMAL,
  1: tc.StepState.GOOD,
  2: tc.StepState.EXCELLENT,
  3: tc.StepState.POOR,
  4: tc.StepState.CENTERED,
  5: tc.StepState.STURDY,
  6: tc.StepState.PLIANT,
  7: tc.StepState.MALLEABLE,
  8: tc.StepState.PRIMED,
  9: tc.StepState.GOOD_OMEN,
  10: tc.StepState.ROBUST,
};

function runCase(tcCase) {
  const { recipe, stats, actions, conditions, fails, starting_quality } = tcCase;
  const craftRecipe = {
    id: 1,
    job: 8,
    rlvl: recipe.rlvl,
    durability: recipe.durability,
    quality: recipe.quality,
    progress: recipe.progress,
    lvl: recipe.job_level ?? 100,
    stars: 0,
    hq: 1,
    quickSynth: 0,
    controlReq: 0,
    craftsmanshipReq: 0,
    unlockId: 0,
    ingredients: [],
    expert: Boolean(recipe.is_expert),
    conditionsFlag: recipe.conditions_flag,
    progressDivider: recipe.progress_divider,
    qualityDivider: recipe.quality_divider,
    progressModifier: recipe.progress_modifier,
    qualityModifier: recipe.quality_modifier,
  };

  const crafterStats = new tc.CrafterStats(
    8,
    stats.craftsmanship,
    stats.control,
    stats.cp,
    Boolean(stats.specialist),
    false,
    stats.level,
    [100, 100, 100, 100, 100, 100, 100, 100]
  );

  const tcActions = actions.map((name) => {
    const Cls = ACTION_MAP[name];
    if (!Cls) throw new Error(`Unknown Teamcraft action: ${name}`);
    return new Cls();
  });

  const stepStates = {};
  for (let i = 0; i < conditions.length; i++) {
    stepStates[i] = COND_TO_STEP_STATE[conditions[i]];
  }

  const sim = new tc.Simulation(
    craftRecipe,
    tcActions,
    crafterStats,
    [],
    stepStates,
    fails || [],
    starting_quality || 0
  );
  const origRandom = Math.random;
  let res;
  try {
    // Non-failed steps must deterministically succeed; failed steps use fails[] (roll = 999).
    Math.random = () => 0;
    res = sim.run(false);
  } finally {
    Math.random = origRandom;
  }

  const trace = [];
  let prog = 0;
  let qual = starting_quality || 0;
  let dur = recipe.durability;
  let cp = stats.cp;

  for (const st of res.steps) {
    prog += (st.addedProgression || 0) + (st.afterBuffTick?.addedProgression || 0);
    qual += (st.addedQuality || 0) + (st.afterBuffTick?.addedQuality || 0);
    dur += (st.solidityDifference || 0) + (st.afterBuffTick?.solidityDifference || 0);
    cp += (st.cpDifference || 0) + (st.afterBuffTick?.cpDifference || 0);
    trace.push({
      progress: prog,
      quality: qual,
      durability: dur,
      cp: cp,
      skipped: Boolean(st.skipped),
      success: st.success,
    });
  }

  const iqBuff = sim.getBuff(tc.Buff.INNER_QUIET);
  return {
    trace,
    final: {
      progress: sim.progression,
      quality: sim.quality,
      durability: sim.durability,
      cp: sim.availableCP,
      inner_quiet: iqBuff ? iqBuff.stacks : 0,
      hq_percent: res.hqPercent,
    },
  };
}

const input = fs.readFileSync(0, "utf8");
const cases = JSON.parse(input);
const results = cases.map(runCase);
process.stdout.write(JSON.stringify(results));
