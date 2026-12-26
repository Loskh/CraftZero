/* CraftZero minimal ACT OverlayPlugin client. */
(function () {
  "use strict";

  const Data = window.CraftZeroData;
  const Bridge = window.OverlayBridge;

  const STORAGE_KEY = "craftzero_overlay_settings_v1";
  const ITEM_ID_CACHE_KEY = "craftzero_item_id_cache_v1";
  const COLLECTABLE_CACHE_KEY = "craftzero_collectable_cache_v1";

  const DEFAULT_SETTINGS = {
    serverUrl: inferDefaultServerUrl(),
    pollMs: 250,
    sims: 512,
    useSpecialist: false,
    useStellarSteadyHand: false,
    useMaterialMiracle: false,
    qualityTier: "max",
    collectableTier: "max",
    defaultStellarCharges: 1,
    manualRecipeId: "",
    profiles: {},
    defaultProfile: {
      craftsmanship: 5400,
      control: 4900,
      manipulation: true,
      splendorous_buff: false,
    },
  };

  function inferDefaultServerUrl() {
    try {
      if (window.location.protocol === "http:" || window.location.protocol === "https:") {
        return window.location.origin;
      }
    } catch {
      // Ignore.
    }
    return "http://127.0.0.1:8765";
  }

  function loadSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return cloneDefaults();
      const parsed = JSON.parse(raw);
      return Object.assign(cloneDefaults(), parsed, {
        profiles: parsed.profiles || {},
        defaultProfile: Object.assign({}, DEFAULT_SETTINGS.defaultProfile, parsed.defaultProfile || {}),
      });
    } catch {
      return cloneDefaults();
    }
  }

  function cloneDefaults() {
    return JSON.parse(JSON.stringify(DEFAULT_SETTINGS));
  }

  function saveSettings() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore storage quota errors.
    }
  }

  function loadItemCache() {
    try {
      return JSON.parse(localStorage.getItem(ITEM_ID_CACHE_KEY) || "{}");
    } catch {
      return {};
    }
  }

  function saveItemCache() {
    try {
      localStorage.setItem(ITEM_ID_CACHE_KEY, JSON.stringify(itemIdCache));
    } catch {
      // Ignore.
    }
  }

  function loadCollectableCache() {
    try {
      return JSON.parse(localStorage.getItem(COLLECTABLE_CACHE_KEY) || "{}");
    } catch {
      return {};
    }
  }

  function saveCollectableCache() {
    try {
      localStorage.setItem(COLLECTABLE_CACHE_KEY, JSON.stringify(collectableCache));
    } catch {
      // Ignore.
    }
  }

  const settings = loadSettings();
  const itemIdCache = loadItemCache();
  const collectableCache = loadCollectableCache();

  function getProfile(jobId) {
    const key = String(jobId);
    if (settings.profiles[key]) {
      return Object.assign({}, DEFAULT_SETTINGS.defaultProfile, settings.profiles[key]);
    }
    return Object.assign({}, DEFAULT_SETTINGS.defaultProfile, settings.defaultProfile);
  }

  function setProfileField(jobId, field, value) {
    const key = String(jobId);
    if (!settings.profiles[key]) {
      settings.profiles[key] = Object.assign({}, settings.defaultProfile);
    }
    settings.profiles[key][field] = value;
    settings.defaultProfile[field] = value;
    saveSettings();
  }

  // Crafting session state tracked from ACT logs + Synthesis addon.
  function createEmptySession() {
    return {
      craftId: `cz-${Date.now()}-${Math.floor(Math.random() * 10000)}`,
      active: false,
      source: "",
      recipeId: 0,
      startingQuality: 0,
      extState: null,
      recipeKey: "",
      matchedRecipe: null,
      isCollectable: false,
      collectabilityTiers: { low: 0, mid: 0, high: 0 },
      collectableMetaRecipeId: 0,
      collectableMeta: null,
      lastObservedAction: null,
      combo: 0,
      trainedPerfectionUsed: false,
      heartAndSoulUsed: false,
      quickInnovationUsed: false,
      carefulObsUsed: 0,
      stellarSteadyHandUsed: 0,
      materialMiracleUsed: false,
      miracleActivatedAtMs: 0,
      miracleRemainingFromLog: 0,
      miracleLogTimestampMs: 0,
      logBuffs: {},
      lastFingerprint: "",
    };
  }

  let session = createEmptySession();
  let primaryPlayer = { id: 0, name: "" };
  let logLinesReceived = 0;
  const recentLogs = [];
  let lastProbeJson = "";
  let currentJobId = 8; // Default CRP until ACT reports player job.
  let currentLevel = 100;
  let currentMaxCp = 640;
  let serverOnline = false;
  let pollTimer = null;
  let pollingBusy = false;
  let adviseAbort = null;
  let recipeLookupAbort = null;
  let iconLoadToken = 0;

  // Regexes aligned with cactbot resources/translations.ts (CN / EN / JA / TC).
  const CRAFT_START_RE = /(?:开始制作“|练习制作|You begin synthesizing |You begin trial synthesis of |の製作を開始した。|の製作練習を開始した。|開始製作“|練習製作)/;
  const CRAFT_END_RE = /(?:制作成功|制作失败|取消了制作|练习制作.*?(?:成功|失败|取消)|You synthesize |You fail to synthesize |You cancel the synthesis|製作に成功した|製作に失敗した|製作を中止した|製作練習に(?:成功|失敗)|製作成功|製作失敗|取消了製作)/;

  // DOM references.
  const elIconBox = document.getElementById("skill-icon-box");
  const elIcon = document.getElementById("skill-icon");
  const elIconFallback = document.getElementById("skill-icon-fallback");
  const elSkillName = document.getElementById("skill-name");

  const elOptSpecialist = document.getElementById("opt-specialist");
  const elOptStellar = document.getElementById("opt-stellar");
  const elOptMiracle = document.getElementById("opt-miracle");
  const elOptQualityTier = document.getElementById("opt-quality-tier");

  const elBtnSettings = document.getElementById("btn-settings");
  const elDrawer = document.getElementById("settings-drawer");

  const elStatusAct = document.getElementById("status-act");
  const elStatusServer = document.getElementById("status-server");
  const elStatusJob = document.getElementById("status-job");

  const elCfgCraft = document.getElementById("cfg-craftsmanship");
  const elCfgControl = document.getElementById("cfg-control");
  const elCfgSims = document.getElementById("cfg-sims");
  const elCfgStellarCharges = document.getElementById("cfg-stellar-charges");
  const elCfgServerUrl = document.getElementById("cfg-server-url");
  const elCfgPollMs = document.getElementById("cfg-poll-ms");
  const elCfgRecipeId = document.getElementById("cfg-recipe-id");
  const elCfgManip = document.getElementById("cfg-manipulation");
  const elCfgSplend = document.getElementById("cfg-splendorous");

  const elBtnProbe = document.getElementById("btn-probe");
  const elBtnCopyProbe = document.getElementById("btn-copy-probe");
  const elBtnDemo = document.getElementById("btn-demo");
  const elBtnReset = document.getElementById("btn-reset");
  const elDebugSummary = document.getElementById("debug-summary");
  const elDebugRaw = document.getElementById("debug-raw");

  function setBadge(el, text, cls) {
    el.textContent = text;
    el.className = "cz-badge" + (cls ? ` ${cls}` : "");
  }

  function renderIdle(message) {
    iconLoadToken++;
    elIcon.classList.remove("visible");
    elIcon.removeAttribute("src");
    elIconBox.className = "cz-icon-box idle";
    elIconFallback.textContent = "CZ";
    elSkillName.textContent = message || "等待制作";
    elSkillName.className = "cz-skill-name idle";
  }

  function renderDone(canFinish) {
    iconLoadToken++;
    elIcon.classList.remove("visible");
    elIcon.removeAttribute("src");
    elIconBox.className = "cz-icon-box done";
    elIconFallback.textContent = canFinish ? "OK" : "--";
    elSkillName.textContent = canFinish ? "制作完成" : "已结束";
    elSkillName.className = "cz-skill-name done";
  }

  function renderError(message) {
    iconLoadToken++;
    elIcon.classList.remove("visible");
    elIcon.removeAttribute("src");
    elIconBox.className = "cz-icon-box idle";
    elIconFallback.textContent = "!";
    elSkillName.textContent = message || "连接失败";
    elSkillName.className = "cz-skill-name error";
  }

  function renderAction(actionId) {
    const meta = Data.getActionMeta(actionId, currentJobId);
    if (!meta) {
      renderError(`未知技能 #${actionId}`);
      return;
    }
    elSkillName.textContent = meta.name;
    elSkillName.className = "cz-skill-name";
    elIconBox.className = "cz-icon-box";
    elIconFallback.textContent = meta.name.slice(0, 1);

    const urls = Data.getIconUrls(meta.iconId);
    if (urls.length === 0) {
      elIcon.classList.remove("visible");
      return;
    }

    const token = ++iconLoadToken;
    let attempt = 0;

    function tryNext() {
      if (token !== iconLoadToken) return;
      if (attempt >= urls.length) {
        elIcon.classList.remove("visible");
        elIconBox.classList.remove("has-image");
        return;
      }
      const candidate = urls[attempt++];
      elIcon.onload = () => {
        if (token !== iconLoadToken) return;
        Data.markProviderPreferred(candidate.idx);
        elIcon.classList.add("visible");
        elIconBox.classList.add("has-image");
      };
      elIcon.onerror = () => {
        if (token !== iconLoadToken) return;
        tryNext();
      };
      elIcon.src = candidate.url;
    }

    tryNext();
  }

  let lastTierOptionsKey = "";

  function hasValidCollectableTiers(tiers) {
    if (!tiers) return false;
    return tiers.low > 0 || tiers.mid > 0 || tiers.high > 0;
  }

  function getActiveTierOptions(isCollectable, tiers) {
    const options = [{ value: "zero", label: "0 品质" }];
    if (isCollectable && hasValidCollectableTiers(tiers)) {
      if (tiers.low > 0) options.push({ value: "tier1", label: `一档 (${tiers.low})` });
      if (tiers.mid > 0) options.push({ value: "tier2", label: `二档 (${tiers.mid})` });
      if (tiers.high > 0) options.push({ value: "tier3", label: `三档 (${tiers.high})` });
    }
    options.push({ value: "max", label: "满品质" });
    return options;
  }

  function syncQualityTierSelect(isCollectable, tiers) {
    const effectiveCollectable = Boolean(isCollectable && hasValidCollectableTiers(tiers));
    const options = getActiveTierOptions(effectiveCollectable, tiers);
    const desired = effectiveCollectable ? settings.collectableTier : settings.qualityTier;
    const validValue = options.some((o) => o.value === desired) ? desired : "max";
    const key = JSON.stringify([options, validValue]);
    if (key === lastTierOptionsKey) return;
    lastTierOptionsKey = key;

    elOptQualityTier.innerHTML = "";
    for (const opt of options) {
      const el = document.createElement("option");
      el.value = opt.value;
      el.textContent = opt.label;
      if (opt.value === validValue) el.selected = true;
      elOptQualityTier.appendChild(el);
    }
    elOptQualityTier.value = validValue;
  }

  function resolveTargetQuality(recipeInfo, isCollectable, tiers) {
    const effectiveCollectable = Boolean(isCollectable && hasValidCollectableTiers(tiers));
    const options = getActiveTierOptions(effectiveCollectable, tiers);
    const desired = effectiveCollectable ? settings.collectableTier : settings.qualityTier;
    const tier = options.some((o) => o.value === desired) ? desired : "max";
    const maxQ = recipeInfo && recipeInfo.quality > 0 ? recipeInfo.quality : 0;
    if (tier === "zero") return 0;
    if (tier === "tier1" && tiers && tiers.low > 0) return maxQ > 0 ? Math.min(maxQ, tiers.low * 10) : tiers.low * 10;
    if (tier === "tier2" && tiers && tiers.mid > 0) return maxQ > 0 ? Math.min(maxQ, tiers.mid * 10) : tiers.mid * 10;
    if (tier === "tier3" && tiers && tiers.high > 0) return maxQ > 0 ? Math.min(maxQ, tiers.high * 10) : tiers.high * 10;
    return null;
  }

  function syncSettingsUI() {
    elOptSpecialist.checked = Boolean(settings.useSpecialist);
    elOptStellar.checked = Boolean(settings.useStellarSteadyHand);
    elOptMiracle.checked = Boolean(settings.useMaterialMiracle);
    syncQualityTierSelect(session.isCollectable, session.collectabilityTiers);

    const prof = getProfile(currentJobId);
    elCfgCraft.value = prof.craftsmanship;
    elCfgControl.value = prof.control;
    elCfgManip.checked = Boolean(prof.manipulation);
    elCfgSplend.checked = Boolean(prof.splendorous_buff);

    elCfgSims.value = settings.sims;
    elCfgStellarCharges.value = settings.defaultStellarCharges;
    elCfgServerUrl.value = settings.serverUrl;
    elCfgPollMs.value = settings.pollMs;
    elCfgRecipeId.value = settings.manualRecipeId || "";

    const jobName = Data.JOB_NAMES[currentJobId] || `Job ${currentJobId}`;
    setBadge(elStatusJob, `职业: ${jobName}`, Data.JOB_NAMES[currentJobId] ? "ok" : "");
  }

  function getServerBaseUrl() {
    return (settings.serverUrl || "http://127.0.0.1:8765").trim().replace(/\/+$/, "");
  }

  async function checkServerHealth() {
    try {
      const controller = new AbortController();
      const t = setTimeout(() => controller.abort(), 1500);
      const resp = await fetch(`${getServerBaseUrl()}/health`, { signal: controller.signal });
      clearTimeout(t);
      if (resp.ok) {
        serverOnline = true;
        setBadge(elStatusServer, "服务: 在线", "ok");
        return true;
      }
    } catch {
      // Offline.
    }
    serverOnline = false;
    setBadge(elStatusServer, "服务: 离线", "err");
    return false;
  }

  // Defensive extraction helpers for FFXIVClientStructs AddonSynthesis JSON.
  function extractText(node) {
    if (node === null || node === undefined) return "";
    if (typeof node === "string") return cleanGameText(node);
    if (typeof node === "number") return String(node);
    if (typeof node === "object") {
      if (typeof node.NodeText === "string") return cleanGameText(node.NodeText);
      if (node.NodeText && typeof node.NodeText === "object" && typeof node.NodeText.Text === "string") {
        return cleanGameText(node.NodeText.Text);
      }
      if (typeof node.Text === "string") return cleanGameText(node.Text);
      if (typeof node.String === "string") return cleanGameText(node.String);
      if (node.AtkTextNode) return extractText(node.AtkTextNode);
    }
    return "";
  }

  function cleanGameText(str) {
    return String(str)
      .replace(/[\uE000-\uF8FF]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function extractInt(node, fallback) {
    const txt = extractText(node).replace(/,/g, "");
    const m = /-?\d+/.exec(txt);
    if (!m) return fallback;
    const val = Number.parseInt(m[0], 10);
    return Number.isFinite(val) ? val : fallback;
  }

  function isNodeVisible(node) {
    if (!node || typeof node !== "object") return false;
    const flags =
      typeof node.NodeFlags === "number"
        ? node.NodeFlags
        : node.AtkResNode && typeof node.AtkResNode.NodeFlags === "number"
          ? node.AtkResNode.NodeFlags
          : null;
    if (flags === null) return true;
    return (flags & 0x10) !== 0;
  }

  function extractPositiveIntIfVisible(node) {
    if (!isNodeVisible(node)) return 0;
    const v = extractInt(node, 0);
    return v > 0 ? v : 0;
  }

  function parseSynthesisAddon(raw) {
    if (!raw || typeof raw !== "object") return null;
    const itemName = extractText(raw.ItemName);
    const maxProgress = extractInt(raw.MaxProgress, 0);
    const startingDurability = extractInt(raw.StartingDurability, 0);
    if (!itemName && maxProgress <= 0 && startingDurability <= 0) {
      return null;
    }
    const conditionText = extractText(raw.Condition);
    const uiStep = extractInt(raw.StepNumber, 1);
    const currentProgress = extractInt(raw.CurrentProgress, 0);
    const currentQuality = extractInt(raw.CurrentQuality, 0);
    const maxQuality = extractInt(raw.MaxQuality, 0);
    const currentDurability = extractInt(raw.CurrentDurability, startingDurability);

    const hqLiteral = extractText(raw.HQLiteral);
    const collectableByLiteral = /收藏价值|collectab|収集価値/i.test(hqLiteral);
    const normalByLiteral = /^(?:hq|优质率|优质|hq率)/i.test(hqLiteral);
    const lowTier = normalByLiteral ? 0 : extractPositiveIntIfVisible(raw.CollectabilityLow);
    const midTier = normalByLiteral ? 0 : extractPositiveIntIfVisible(raw.CollectabilityMid);
    const highTier = normalByLiteral ? 0 : extractPositiveIntIfVisible(raw.CollectabilityHigh);
    const isCollectable = Boolean(!normalByLiteral && (collectableByLiteral || lowTier > 0 || midTier > 0 || highTier > 0));

    const effects = {};
    for (let i = 1; i <= 9; i++) {
      const eff = raw[`CraftEffect${i}`];
      if (!eff || typeof eff !== "object") continue;
      const name = extractText(eff.Name);
      if (!name) continue;
      const mapped = Data.STATUS_NAME_TO_FIELD[name];
      if (!mapped) continue;
      if (mapped.type === "bool") {
        effects[mapped.field] = true;
      } else if (mapped.type === "stack") {
        const rem = extractInt(eff.StepsRemaining, 0);
        if (rem > 0) effects[mapped.field] = rem;
      }
    }

    return {
      itemName,
      conditionText,
      condition: Data.parseCondition(conditionText),
      uiStep,
      step: Math.max(0, uiStep - 1),
      progress: currentProgress,
      maxProgress,
      quality: currentQuality,
      maxQuality,
      durability: currentDurability,
      maxDurability: startingDurability,
      hqLiteral,
      normalByLiteral,
      isCollectable,
      collectabilityTiers: { low: lowTier, mid: midTier, high: highTier },
      effects,
    };
  }

  function parseCombatantEffects(combatant) {
    const out = {};
    if (!combatant || !Array.isArray(combatant.Effects)) return out;
    for (const eff of combatant.Effects) {
      const id = Number(eff.BuffID);
      const spec = Data.STATUS_ID_TO_FIELD[id];
      if (!spec) continue;
      if (spec.type === "bool") {
        out[spec.field] = true;
      } else if (spec.type === "stack") {
        const stack = Number(eff.Stack) || 0;
        if (stack > 0) out[spec.field] = stack;
      } else if (spec.type === "seconds") {
        const timer = Number(eff.Timer) || 0;
        if (timer > 0) out[spec.field] = timer;
      }
    }
    return out;
  }

  function recordAction(actionId) {
    if (actionId === null || actionId === undefined) return;
    session.lastObservedAction = actionId;
    if (actionId === 30) session.trainedPerfectionUsed = true;
    if (actionId === 32) session.heartAndSoulUsed = true;
    if (actionId === 33) session.carefulObsUsed = Math.min(3, session.carefulObsUsed + 1);
    if (actionId === 34) session.quickInnovationUsed = true;
    if (actionId === 35) session.stellarSteadyHandUsed += 1;
    if (actionId === 37) {
      session.materialMiracleUsed = true;
      session.miracleActivatedAtMs = Date.now();
    }

    // Update combo matching craftzero-core/src/rules.rs.
    if (actionId === 37) {
      // Material Miracle keeps combo state unchanged.
    } else if (actionId === 6) {
      session.combo = 1; // BasicTouch
    } else if (actionId === 7 && session.combo === 1) {
      session.combo = 2; // StandardTouch combo
    } else if (actionId === 31) {
      session.combo = 3; // Observe
    } else {
      session.combo = 0;
    }
  }

  function resetSession() {
    session = createEmptySession();
    syncQualityTierSelect(false, { low: 0, mid: 0, high: 0 });
  }

  function pushRecentLog(line) {
    recentLogs.push(line.slice(0, 12).join("|"));
    if (recentLogs.length > 30) {
      recentLogs.shift();
    }
  }

  function handleLogLine(ev) {
    const line = ev && ev.line;
    if (!Array.isArray(line) || line.length < 2) return;
    logLinesReceived += 1;
    const type = line[0];

    // 00: Game system log (craft start/finish/fail/cancel).
    if (type === "00") {
      pushRecentLog(line);
      const msg = line[4] || "";
      if (CRAFT_START_RE.test(msg)) {
        resetSession();
        session.active = true;
      } else if (CRAFT_END_RE.test(msg)) {
        session.active = false;
        session.lastFingerprint = "";
      }
      return;
    }

    // 21 / 22: NetworkAbility / NetworkAOEAbility.
    if (type === "21" || type === "22") {
      const sourceId = parseInt(line[2], 16) || 0;
      const sourceName = line[3] || "";
      const isMe = (primaryPlayer.id && sourceId === primaryPlayer.id) || (primaryPlayer.name && sourceName === primaryPlayer.name);
      if (!isMe) return;
      pushRecentLog(line);
      const gameActionId = parseInt(line[4], 16) || 0;
      const actionName = line[5] || "";
      const czId = Data.resolveActionId(actionName, gameActionId);
      if (czId !== null) {
        recordAction(czId);
        session.lastFingerprint = "";
      }
      return;
    }

    // 26: NetworkBuff (GainsEffect).
    if (type === "26") {
      const targetId = parseInt(line[7], 16) || 0;
      const targetName = line[8] || "";
      const isMe = (primaryPlayer.id && targetId === primaryPlayer.id) || (primaryPlayer.name && targetName === primaryPlayer.name);
      if (!isMe) return;
      pushRecentLog(line);
      const statusId = parseInt(line[2], 16) || 0;
      const duration = Number.parseFloat(line[4]) || 0;
      const count = Number.parseInt(line[9], 10) || 0;
      const spec = Data.STATUS_ID_TO_FIELD[statusId];
      if (!spec) return;
      if (spec.type === "bool") {
        session.logBuffs[spec.field] = true;
      } else if (spec.type === "stack") {
        session.logBuffs[spec.field] = count > 0 ? count : 1;
      } else if (spec.type === "seconds") {
        session.miracleRemainingFromLog = Math.min(45, Math.max(0, duration));
        session.miracleLogTimestampMs = Date.now();
        session.materialMiracleUsed = true;
      }
      session.lastFingerprint = "";
      return;
    }

    // 30: NetworkBuffRemove (LosesEffect).
    if (type === "30") {
      const targetId = parseInt(line[7], 16) || 0;
      const targetName = line[8] || "";
      const isMe = (primaryPlayer.id && targetId === primaryPlayer.id) || (primaryPlayer.name && targetName === primaryPlayer.name);
      if (!isMe) return;
      pushRecentLog(line);
      const statusId = parseInt(line[2], 16) || 0;
      const spec = Data.STATUS_ID_TO_FIELD[statusId];
      if (!spec) return;
      if (spec.type === "seconds") {
        session.miracleRemainingFromLog = 0;
        session.miracleLogTimestampMs = 0;
        session.miracleActivatedAtMs = 0;
      } else {
        delete session.logBuffs[spec.field];
      }
      session.lastFingerprint = "";
    }
  }

  async function resolveItemIdByName(itemName) {
    if (!itemName) return null;
    if (Object.prototype.hasOwnProperty.call(itemIdCache, itemName)) {
      return itemIdCache[itemName] || null;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1200);
    try {
      const url = `https://xivapi-v2.xivcdn.com/api/search?sheets=Item&query=${encodeURIComponent(`Name="${itemName}"`)}&fields=Name&limit=5`;
      const resp = await fetch(url, { signal: controller.signal });
      clearTimeout(timer);
      if (!resp.ok) return null;
      const json = await resp.json();
      const hit = (json.results || []).find((r) => r.fields && r.fields.Name === itemName);
      if (hit && hit.row_id) {
        itemIdCache[itemName] = Number(hit.row_id);
        saveItemCache();
        return itemIdCache[itemName];
      }
    } catch {
      clearTimeout(timer);
    }
    return null;
  }

  async function lookupCollectableMeta(recipeId) {
    if (!recipeId || recipeId <= 0) return null;
    const key = String(recipeId);
    if (Object.prototype.hasOwnProperty.call(collectableCache, key)) {
      return collectableCache[key];
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1200);
    try {
      const url = `https://xivapi-v2.xivcdn.com/api/sheet/Recipe/${recipeId}?fields=ItemResult.IsCollectable,CollectableMetadataKey,CollectableMetadata`;
      const resp = await fetch(url, { signal: controller.signal });
      clearTimeout(timer);
      if (!resp.ok) return null;
      const json = await resp.json();
      const fields = json && json.fields;
      const isColl = Boolean(fields && fields.ItemResult && fields.ItemResult.fields && fields.ItemResult.fields.IsCollectable === true);
      let meta = { isCollectable: false, low: 0, mid: 0, high: 0 };
      if (isColl) {
        const mf = fields.CollectableMetadata && fields.CollectableMetadata.fields;
        const low = Number(mf && (mf.LowCollectability ?? mf.BaseCollectableRating)) || 0;
        const mid = Number(mf && (mf.MidCollectability ?? mf.MidCollectableRating)) || 0;
        const high = Number(mf && (mf.HighCollectability ?? mf.HighCollectableRating)) || 0;
        meta = {
          isCollectable: true,
          low: low > 0 ? Math.trunc(low) : 0,
          mid: mid > 0 ? Math.trunc(mid) : 0,
          high: high > 0 ? Math.trunc(high) : 0,
        };
      }
      collectableCache[key] = meta;
      saveCollectableCache();
      return meta;
    } catch {
      clearTimeout(timer);
      return null;
    }
  }

  async function lookupRecipe(syn) {
    if (recipeLookupAbort) {
      recipeLookupAbort.abort();
    }
    recipeLookupAbort = new AbortController();
    const signal = recipeLookupAbort.signal;

    const base = getServerBaseUrl();
    const manualId = Number.parseInt(settings.manualRecipeId, 10);
    if (Number.isFinite(manualId) && manualId > 0) {
      try {
        const resp = await fetch(`${base}/recipes/lookup?recipe_id=${manualId}&level=${currentLevel}`, { signal });
        if (resp.ok) {
          const data = await resp.json();
          if (data.matches && data.matches.length > 0) return data.matches[0];
        }
      } catch {
        // Fall through to auto lookup.
      }
    }

    const itemId = await resolveItemIdByName(syn.itemName);
    const params = new URLSearchParams({
      durability: String(syn.maxDurability),
      progress: String(syn.maxProgress),
      quality: String(syn.maxQuality),
      job_id: String(currentJobId),
      level: String(currentLevel),
      limit: "5",
    });

    if (itemId) {
      params.set("item_id", String(itemId));
      try {
        const resp = await fetch(`${base}/recipes/lookup?${params.toString()}`, { signal });
        if (resp.ok) {
          const data = await resp.json();
          if (data.matches && data.matches.length > 0) return data.matches[0];
        }
      } catch (err) {
        if (err && err.name === "AbortError") return null;
      }
      params.delete("item_id");
    }

    try {
      const resp = await fetch(`${base}/recipes/lookup?${params.toString()}`, { signal });
      if (resp.ok) {
        const data = await resp.json();
        if (data.matches && data.matches.length > 0) return data.matches[0];
      }
    } catch {
      // Ignore.
    }
    return null;
  }

  function buildAdvisePayload(syn, recipeInfo, cp, maxCp, mergedBuffs) {
    const prof = getProfile(currentJobId);

    const stellarInitial = settings.useStellarSteadyHand
      ? (recipeInfo.stellar_steady_hand_charges > 0
          ? recipeInfo.stellar_steady_hand_charges
          : Math.max(1, Number(settings.defaultStellarCharges) || 1))
      : 0;
    const stellarRemaining = settings.useStellarSteadyHand
      ? Math.max(0, stellarInitial - session.stellarSteadyHandUsed)
      : 0;

    // Determine Material Miracle state strictly obeying backend mutex rule.
    let miracleRemaining = 0;
    if (mergedBuffs.material_miracle_remaining_seconds > 0) {
      miracleRemaining = mergedBuffs.material_miracle_remaining_seconds;
    } else if (session.miracleRemainingFromLog > 0 && session.miracleLogTimestampMs > 0) {
      const elapsedSec = (Date.now() - session.miracleLogTimestampMs) / 1000;
      miracleRemaining = Math.max(0, session.miracleRemainingFromLog - elapsedSec);
    } else if (session.miracleActivatedAtMs > 0) {
      const elapsedSec = (Date.now() - session.miracleActivatedAtMs) / 1000;
      miracleRemaining = Math.max(0, 45 - elapsedSec);
    }
    miracleRemaining = Math.min(45, Math.max(0, miracleRemaining));

    const miracleAvailable = settings.useMaterialMiracle && !session.materialMiracleUsed && miracleRemaining <= 0;
    const targetQuality = resolveTargetQuality(recipeInfo, session.isCollectable, session.collectabilityTiers);

    return {
      schema_version: 4,
      craft_id: session.craftId,
      state_source: "live",
      observed_action: session.lastObservedAction,
      starting_quality: syn.step === 0 ? syn.quality : 0,
      target_quality: targetQuality,
      sims: Math.min(2048, Math.max(1, Number(settings.sims) || 512)),
      recipe: {
        recipe_id: recipeInfo.recipe_id ?? null,
        is_expert: Boolean(recipeInfo.is_expert),
        job_level: recipeInfo.job_level || 100,
        rlvl: recipeInfo.rlvl ?? null,
        conditions_flag: recipeInfo.conditions_flag ?? 15,
        durability: recipeInfo.durability,
        quality: recipeInfo.quality,
        progress: recipeInfo.progress,
        quality_modifier: recipeInfo.quality_modifier,
        quality_divider: recipeInfo.quality_divider,
        progress_modifier: recipeInfo.progress_modifier,
        progress_divider: recipeInfo.progress_divider,
        stellar_steady_hand_charges: stellarInitial,
      },
      stats: {
        craftsmanship: Math.max(1, Number(prof.craftsmanship) || 5400),
        control: Math.max(1, Number(prof.control) || 4900),
        cp: Math.max(1, Number(maxCp) || 640),
        level: Math.max(1, Number(currentLevel) || 100),
        manipulation: Boolean(prof.manipulation),
        splendorous_buff: Boolean(prof.splendorous_buff),
        specialist: Boolean(settings.useSpecialist),
      },
      state: {
        step: syn.step,
        progress: syn.progress,
        quality: syn.quality,
        durability: syn.durability,
        cp: Math.max(0, Number(cp) || 0),
        condition: syn.condition,
        inner_quiet: Number(mergedBuffs.inner_quiet) || 0,
        muscle_memory: Number(mergedBuffs.muscle_memory) || 0,
        waste_not: Number(mergedBuffs.waste_not) || 0,
        veneration: Number(mergedBuffs.veneration) || 0,
        innovation: Number(mergedBuffs.innovation) || 0,
        great_strides: Number(mergedBuffs.great_strides) || 0,
        manipulation: Number(mergedBuffs.manipulation) || 0,
        final_appraisal: Number(mergedBuffs.final_appraisal) || 0,
        stellar_steady_hand: Number(mergedBuffs.stellar_steady_hand) || 0,
        trained_perfection_active: Boolean(mergedBuffs.trained_perfection_active),
        trained_perfection_used: Boolean(session.trainedPerfectionUsed),
        heart_and_soul_active: Boolean(mergedBuffs.heart_and_soul_active),
        heart_and_soul_used: Boolean(session.heartAndSoulUsed),
        quick_innovation_used: Boolean(session.quickInnovationUsed),
        careful_obs_used: Number(session.carefulObsUsed) || 0,
        stellar_steady_hand_charges: stellarRemaining,
        expedience_active: Boolean(mergedBuffs.expedience_active),
        combo: Number(session.combo) || 0,
        material_miracle_available: miracleAvailable,
        material_miracle_remaining_seconds: miracleAvailable ? 0.0 : miracleRemaining,
      },
    };
  }

  async function requestAdvise(payload) {
    if (adviseAbort) {
      adviseAbort.abort();
    }
    adviseAbort = new AbortController();
    const signal = adviseAbort.signal;

    try {
      const resp = await fetch(`${getServerBaseUrl()}/advise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
      if (!resp.ok) {
        serverOnline = resp.status < 500;
        setBadge(elStatusServer, `服务: HTTP ${resp.status}`, "err");
        renderError(`请求错误 ${resp.status}`);
        return;
      }
      const data = await resp.json();
      serverOnline = true;
      setBadge(elStatusServer, `服务: ${Math.round(data.elapsed_ms || 0)}ms`, "ok");

      if (data.terminal || data.action === null || data.action === undefined) {
        renderDone(Boolean(data.can_finish));
      } else {
        renderAction(Number(data.action));
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      serverOnline = false;
      setBadge(elStatusServer, "服务: 离线", "err");
      renderError("服务未连接");
    }
  }

  function updateDebugView(syn, cp, maxCp, rawAddon) {
    const parts = [];
    if (syn) {
      const rid = session.matchedRecipe ? `#${session.matchedRecipe.recipe_id}` : "未匹配";
      const tq = resolveTargetQuality(session.matchedRecipe, session.isCollectable, session.collectabilityTiers);
      const tqText = tq === null ? "满品质" : String(tq);
      const typeText = session.isCollectable && hasValidCollectableTiers(session.collectabilityTiers)
        ? `收藏品 (${session.collectabilityTiers.low}/${session.collectabilityTiers.mid}/${session.collectabilityTiers.high})`
        : "普通配方";
      parts.push(`配方: ${syn.itemName || "-"} (${rid}) | ${typeText}`);
      parts.push(`目标品质: ${tqText}`);
      parts.push(`步数: ${syn.uiStep} (step=${syn.step}) | 球色: ${syn.conditionText || "通常"} (${syn.condition})`);
      parts.push(`进展: ${syn.progress}/${syn.maxProgress} | 品质: ${syn.quality}/${syn.maxQuality}`);
      parts.push(`耐久: ${syn.durability}/${syn.maxDurability} | CP: ${cp}/${maxCp}`);
    } else {
      parts.push("尚未检测到 Synthesis 窗口");
    }
    elDebugSummary.textContent = parts.join("\n");
    if (rawAddon !== undefined) {
      try {
        elDebugRaw.textContent = JSON.stringify(rawAddon, null, 2);
      } catch {
        elDebugRaw.textContent = String(rawAddon);
      }
    }
  }

  function copyTextFallback(text) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      ta.style.top = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }

  async function copyProbeJson() {
    if (!lastProbeJson) {
      await runProbe();
    }
    if (!lastProbeJson) return;
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(lastProbeJson);
        copied = true;
      } catch {
        copied = copyTextFallback(lastProbeJson);
      }
    } else {
      copied = copyTextFallback(lastProbeJson);
    }
    if (elBtnCopyProbe) {
      const orig = "复制 JSON";
      elBtnCopyProbe.textContent = copied ? "已复制" : "请看Console";
      setTimeout(() => {
        elBtnCopyProbe.textContent = orig;
      }, 1500);
    }
  }

  async function runProbe() {
    const diag = Bridge.getDiagnostics();
    const report = {
      time: new Date().toISOString(),
      bridge: diag,
      version: null,
      language: null,
      primaryPlayer,
      logLinesReceived,
      combatant: null,
      craftZeroExtension: null,
      hudAddonPresent: null,
      synthesis: null,
      recentLogs: recentLogs.slice(),
    };

    const summaryLines = [];
    if (!diag.available) {
      if (!diag.hasOverlayPluginApi && !diag.wsUrl) {
        summaryLines.push("未检测到 OverlayPluginApi（请在 ACT OverlayPlugin 中加载，或附加 ?OVERLAY_WS=...）");
      } else if (diag.hasOverlayPluginApi && !diag.apiReady) {
        summaryLines.push("已检测到 OverlayPluginApi，但 ready=false，正在等待初始化...");
      } else {
        summaryLines.push(`OverlayBridge 未就绪 (mode=${diag.mode})`);
      }
      lastProbeJson = JSON.stringify(report, null, 2);
      elDebugSummary.textContent = summaryLines.join("\n");
      elDebugRaw.textContent = lastProbeJson;
      console.log("[CraftZero Probe]", report);
      console.log("[CraftZero Probe JSON]\n" + lastProbeJson);
      return;
    }

    elDebugSummary.textContent = "正在探测 OverlayPlugin 接口...";
    const [verResp, langResp, extState, rawSyn, rawHud] = await Promise.all([
      Bridge.call({ call: "getVersion" }, 1500),
      Bridge.call({ call: "getLanguage" }, 1500),
      Bridge.call({ call: "getCraftZeroState" }, 1500),
      Bridge.call({ call: "getFFXIVCSAddonSlow", name: "Synthesis" }, 2500),
      Bridge.call({ call: "getFFXIVCSAddonSlow", name: "Hud" }, 2500),
    ]);
    report.version = verResp;
    report.language = langResp;
    report.craftZeroExtension = extState;
    report.synthesis = rawSyn;
    report.hudAddonPresent = rawHud === null || rawHud === undefined ? false : (rawHud && rawHud.__error ? rawHud.__error : Object.keys(rawHud).length > 0);

    const combQuery = primaryPlayer.id
      ? { call: "getCombatants", ids: [primaryPlayer.id] }
      : primaryPlayer.name
        ? { call: "getCombatants", names: [primaryPlayer.name] }
        : { call: "getCombatants" };
    const combResp = await Bridge.call(combQuery, 1500);
    const combList = combResp && Array.isArray(combResp.combatants) ? combResp.combatants : [];
    const me = combList[0] || null;
    if (me) {
      report.combatant = {
        ID: me.ID,
        Name: me.Name,
        Job: me.Job,
        Level: me.Level,
        CurrentCP: me.CurrentCP,
        MaxCP: me.MaxCP,
        Effects: Array.isArray(me.Effects)
          ? me.Effects.map((e) => ({ BuffID: e.BuffID, Stack: e.Stack, Timer: e.Timer }))
          : [],
      };
    }

    if (extState && extState.loaded) {
      summaryLines.push(
        `CraftZeroExtension: 已加载 | 订阅=${extState.subscribed} | 已捕包=${extState.packetCount}` +
        (extState.lastOpcode ? ` | opcode=0x${Number(extState.lastOpcode).toString(16).toUpperCase()}` : "")
      );
      if (extState.lastEvent) {
        const le = extState.lastEvent;
        summaryLines.push(`最近事件: ${le.kind} recipe=${le.recipeId} step=${le.step} P=${le.progress} Q=${le.quality} D=${le.durability} cond=${le.rawCondition}->${le.condition}`);
      }
    } else {
      summaryLines.push("CraftZeroExtension: 未加载（请将 CraftZeroExtension.dll 加入 ACT 插件列表）");
    }

    const syn = parseSynthesisAddon(rawSyn);
    if (rawSyn === null || rawSyn === undefined) {
      summaryLines.push("getFFXIVCSAddonSlow('Synthesis') 返回 null（国服 7.x 可使用 CraftZeroExtension）");
    } else if (rawSyn && rawSyn.__error) {
      summaryLines.push(`getFFXIVCSAddonSlow 调用异常: ${rawSyn.__error}`);
    } else if (typeof rawSyn === "object" && Object.keys(rawSyn).length === 0) {
      summaryLines.push("getFFXIVCSAddonSlow('Synthesis') 返回空对象 {}（常见于内存结构不匹配或未读取到节点）");
    } else if (!syn) {
      summaryLines.push(`已收到 Synthesis 对象（${Object.keys(rawSyn).length} 个字段），但未识别到有效制作字段，请查看下方原始 JSON`);
    } else {
      const rid = session.matchedRecipe ? `#${session.matchedRecipe.recipe_id}` : "未匹配";
      const tq = resolveTargetQuality(session.matchedRecipe, session.isCollectable, session.collectabilityTiers);
      summaryLines.push(`配方: ${syn.itemName || "-"} (${rid}) | 目标品质: ${tq === null ? "满品质" : tq}`);
      summaryLines.push(`步数: ${syn.uiStep} (step=${syn.step}) | 球色: ${syn.conditionText || "通常"} (${syn.condition})`);
      summaryLines.push(`进展: ${syn.progress}/${syn.maxProgress} | 品质: ${syn.quality}/${syn.maxQuality}`);
      summaryLines.push(`耐久: ${syn.durability}/${syn.maxDurability} | CP: ${me ? `${me.CurrentCP}/${me.MaxCP}` : "-"}`);
    }

    if (verResp && verResp.version) {
      summaryLines.push(`OverlayPlugin: ${verResp.version}${langResp && langResp.region ? ` | ${langResp.region}` : ""}`);
    }
    summaryLines.push(`LogLine 计数: ${logLinesReceived} | 已缓存相关日志: ${recentLogs.length}`);

    elDebugSummary.textContent = summaryLines.join("\n");
    try {
      lastProbeJson = JSON.stringify(report, null, 2);
      elDebugRaw.textContent = lastProbeJson;
      console.log("[CraftZero Probe]", report);
      console.log("[CraftZero Probe JSON]\n" + lastProbeJson);
    } catch {
      lastProbeJson = String(report);
      elDebugRaw.textContent = lastProbeJson;
      console.log("[CraftZero Probe]", report);
    }
  }

  async function pollOnce(forceUpdateRaw) {
    if (pollingBusy) return;
    pollingBusy = true;

    const diag = Bridge.getDiagnostics();
    const avail = diag.available;
    setBadge(
      elStatusAct,
      avail
        ? `ACT: ${diag.mode.toUpperCase()}`
        : diag.hasOverlayPluginApi
          ? "ACT: 等待就绪"
          : "ACT: 等待连接",
      avail ? "ok" : "warn"
    );

    if (!avail) {
      if (forceUpdateRaw) {
        await runProbe();
      }
      pollingBusy = false;
      scheduleNextPoll(800);
      return;
    }

    let nextDelay = 800;
    try {
      const rawAddon = await Bridge.call({ call: "getFFXIVCSAddonSlow", name: "Synthesis" });
      const syn = parseSynthesisAddon(rawAddon);
      if (!syn) {
        if (session.isCollectable) {
          session.isCollectable = false;
          session.collectabilityTiers = { low: 0, mid: 0, high: 0 };
          syncQualityTierSelect(false, session.collectabilityTiers);
        }
        if (forceUpdateRaw) updateDebugView(null, 0, currentMaxCp, rawAddon);
        pollingBusy = false;
        scheduleNextPoll(nextDelay);
        return;
      }

      nextDelay = Math.max(100, Number(settings.pollMs) || 250);

      // Query primary player combatant for job, level, CP, and Buffs.
      const query = primaryPlayer.id
        ? { call: "getCombatants", ids: [primaryPlayer.id] }
        : primaryPlayer.name
          ? { call: "getCombatants", names: [primaryPlayer.name] }
          : { call: "getCombatants" };
      const combResp = await Bridge.call(query);
      const combList = combResp && Array.isArray(combResp.combatants) ? combResp.combatants : [];
      const me = combList[0] || null;

      let cp = currentMaxCp;
      let maxCp = currentMaxCp;
      let combatantBuffs = {};
      if (me) {
        if (!primaryPlayer.id && me.ID) {
          primaryPlayer.id = Number(me.ID) || 0;
        }
        if (!primaryPlayer.name && me.Name) {
          primaryPlayer.name = String(me.Name);
        }
        if (me.Job >= 8 && me.Job <= 15 && me.Job !== currentJobId) {
          currentJobId = me.Job;
          syncSettingsUI();
        }
        if (me.Level > 0) currentLevel = me.Level;
        if (me.MaxCP > 0) {
          maxCp = me.MaxCP;
          currentMaxCp = me.MaxCP;
        }
        if (typeof me.CurrentCP === "number") cp = me.CurrentCP;
        combatantBuffs = parseCombatantEffects(me);
      }

      const recipeKey = `${syn.itemName}|${syn.maxDurability}|${syn.maxProgress}|${syn.maxQuality}|${currentJobId}|${settings.manualRecipeId}`;
      if (recipeKey !== session.recipeKey) {
        resetSession();
        session.active = true;
        session.recipeKey = recipeKey;
        session.matchedRecipe = await lookupRecipe(syn);
      }

      // Resolve collectable state & tiers from AddonSynthesis, falling back to XIVAPI Recipe metadata.
      const synTiers = syn.collectabilityTiers || { low: 0, mid: 0, high: 0 };
      let isCollectable = Boolean(syn.isCollectable);
      let tiers = { low: synTiers.low, mid: synTiers.mid, high: synTiers.high };

      if (!syn.normalByLiteral && session.matchedRecipe && session.matchedRecipe.recipe_id) {
        const rid = session.matchedRecipe.recipe_id;
        if (!isCollectable || !hasValidCollectableTiers(tiers)) {
          if (session.collectableMetaRecipeId !== rid) {
            session.collectableMetaRecipeId = rid;
            session.collectableMeta = await lookupCollectableMeta(rid);
          }
          if (session.collectableMeta && session.collectableMeta.isCollectable) {
            isCollectable = true;
            tiers = {
              low: tiers.low || session.collectableMeta.low,
              mid: tiers.mid || session.collectableMeta.mid,
              high: tiers.high || session.collectableMeta.high,
            };
          }
        }
      }

      session.isCollectable = isCollectable;
      session.collectabilityTiers = tiers;
      syncQualityTierSelect(session.isCollectable, session.collectabilityTiers);

      if (forceUpdateRaw || !elDrawer.classList.contains("hidden")) {
        updateDebugView(syn, cp, maxCp, rawAddon);
      }

      if (!session.matchedRecipe) {
        renderError("未匹配配方");
        pollingBusy = false;
        scheduleNextPoll(nextDelay);
        return;
      }

      const mergedBuffs = Object.assign({}, session.logBuffs, syn.effects, combatantBuffs);
      const payload = buildAdvisePayload(syn, session.matchedRecipe, cp, maxCp, mergedBuffs);
      const fp = JSON.stringify([
        payload.recipe.recipe_id,
        payload.recipe.stellar_steady_hand_charges,
        payload.target_quality,
        payload.stats.specialist,
        payload.stats.craftsmanship,
        payload.stats.control,
        payload.stats.manipulation,
        payload.stats.splendorous_buff,
        payload.state.step,
        payload.state.progress,
        payload.state.quality,
        payload.state.durability,
        payload.state.cp,
        payload.state.condition,
        payload.state.inner_quiet,
        payload.state.muscle_memory,
        payload.state.waste_not,
        payload.state.veneration,
        payload.state.innovation,
        payload.state.great_strides,
        payload.state.manipulation,
        payload.state.final_appraisal,
        payload.state.stellar_steady_hand,
        payload.state.stellar_steady_hand_charges,
        payload.state.trained_perfection_active,
        payload.state.trained_perfection_used,
        payload.state.heart_and_soul_active,
        payload.state.heart_and_soul_used,
        payload.state.quick_innovation_used,
        payload.state.careful_obs_used,
        payload.state.expedience_active,
        payload.state.combo,
        payload.state.material_miracle_available,
        Math.round(payload.state.material_miracle_remaining_seconds),
      ]);

      if (fp !== session.lastFingerprint) {
        session.lastFingerprint = fp;
        await requestAdvise(payload);
      }
    } catch (err) {
      console.error("[CraftZeroOverlay] poll error:", err);
    } finally {
      pollingBusy = false;
      scheduleNextPoll(nextDelay);
    }
  }

  function scheduleNextPoll(delayMs) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(() => pollOnce(false), delayMs);
  }

  async function runDemoTest() {
    elSkillName.textContent = "请求中...";
    elSkillName.className = "cz-skill-name idle";
    const prof = getProfile(currentJobId);
    const demoRecipe = {
      recipe_id: 36208,
      is_expert: true,
      job_level: 100,
      rlvl: 740,
      conditions_flag: 15,
      durability: 70,
      quality: 18000,
      progress: 6600,
      quality_modifier: 100,
      quality_divider: 165,
      progress_modifier: 100,
      progress_divider: 270,
      stellar_steady_hand_charges: 0,
    };
    const demoSyn = {
      itemName: "模拟测试配方",
      conditionText: "通常",
      condition: 0,
      uiStep: 1,
      step: 0,
      progress: 0,
      maxProgress: 6600,
      quality: 0,
      maxQuality: 18000,
      durability: 70,
      maxDurability: 70,
    };
    const payload = buildAdvisePayload(demoSyn, demoRecipe, 640, 640, {});
    payload.state_source = "preview";
    payload.stats.craftsmanship = Math.max(1, Number(prof.craftsmanship) || 5400);
    payload.stats.control = Math.max(1, Number(prof.control) || 4900);
    await requestAdvise(payload);
  }

  async function fetchPrimaryCombatant() {
    const query = primaryPlayer.id
      ? { call: "getCombatants", ids: [primaryPlayer.id] }
      : primaryPlayer.name
        ? { call: "getCombatants", names: [primaryPlayer.name] }
        : { call: "getCombatants" };
    const combResp = await Bridge.call(query, 1500);
    const combList = combResp && Array.isArray(combResp.combatants) ? combResp.combatants : [];
    const me = combList[0] || null;
    if (me) {
      if (!primaryPlayer.id && me.ID) primaryPlayer.id = Number(me.ID) || 0;
      if (!primaryPlayer.name && me.Name) primaryPlayer.name = String(me.Name);
      if (me.Job >= 8 && me.Job <= 15 && me.Job !== currentJobId) {
        currentJobId = me.Job;
        syncSettingsUI();
      }
      if (me.Level > 0) currentLevel = me.Level;
      if (me.MaxCP > 0) currentMaxCp = me.MaxCP;
    }
    return me;
  }

  async function lookupRecipeById(recipeId) {
    if (!recipeId || recipeId <= 0) return null;
    try {
      const resp = await fetch(`${getServerBaseUrl()}/recipes/lookup?recipe_id=${recipeId}&level=${currentLevel}`);
      if (!resp.ok) return null;
      const data = await resp.json();
      if (data.matches && data.matches.length > 0) return data.matches[0];
    } catch {
      // Ignore.
    }
    return null;
  }

  async function adviseFromExtension() {
    if (!session.active || !session.matchedRecipe || !session.extState) return;
    const recipeInfo = session.matchedRecipe;
    const es = session.extState;

    if (es.progress >= recipeInfo.progress) {
      renderDone(true);
      return;
    }
    if (es.durability <= 0) {
      renderDone(false);
      return;
    }

    const me = await fetchPrimaryCombatant();
    const maxCp = me && me.MaxCP > 0 ? me.MaxCP : currentMaxCp;
    const cp = me && typeof me.CurrentCP === "number" ? me.CurrentCP : maxCp;
    const combatantBuffs = parseCombatantEffects(me);
    const mergedBuffs = Object.assign({}, session.logBuffs, combatantBuffs);

    const syn = {
      itemName: `#${recipeInfo.recipe_id}`,
      conditionText: "",
      condition: es.condition,
      uiStep: es.step + 1,
      step: es.step,
      progress: es.progress,
      maxProgress: recipeInfo.progress,
      quality: es.quality,
      maxQuality: recipeInfo.quality,
      durability: es.durability,
      maxDurability: recipeInfo.durability,
      effects: {},
    };

    const payload = buildAdvisePayload(syn, recipeInfo, cp, maxCp, mergedBuffs);
    if (!elDrawer.classList.contains("hidden")) {
      updateDebugView(syn, cp, maxCp);
    }
    await requestAdvise(payload);
  }

  async function handleCraftExtensionEvent(ev) {
    const d = (ev && ev.detail) ? ev.detail : ev;
    if (!d || typeof d !== "object" || !d.kind) return;

    if (d.kind === "start") {
      const rid = Number(d.recipeId) || Number.parseInt(settings.manualRecipeId, 10) || 0;
      resetSession();
      session.active = true;
      session.source = "extension";
      session.recipeId = rid;
      session.startingQuality = Number(d.startingQuality) || 0;

      if (rid <= 0) {
        renderError("未读取配方ID");
        return;
      }

      session.matchedRecipe = await lookupRecipeById(rid);
      if (!session.matchedRecipe) {
        renderError(`未匹配配方 #${rid}`);
        return;
      }

      const meta = await lookupCollectableMeta(rid);
      session.collectableMetaRecipeId = rid;
      session.collectableMeta = meta;
      if (meta && meta.isCollectable) {
        session.isCollectable = true;
        session.collectabilityTiers = { low: meta.low, mid: meta.mid, high: meta.high };
      } else {
        session.isCollectable = false;
        session.collectabilityTiers = { low: 0, mid: 0, high: 0 };
      }
      syncQualityTierSelect(session.isCollectable, session.collectabilityTiers);

      session.extState = {
        step: 0,
        progress: 0,
        quality: session.startingQuality,
        durability: session.matchedRecipe.durability,
        condition: 0,
      };
      await adviseFromExtension();
      return;
    }

    if (d.kind === "step") {
      if (!session.matchedRecipe) {
        const fallbackRid = Number.parseInt(settings.manualRecipeId, 10) || 0;
        if (fallbackRid > 0) {
          session.source = "extension";
          session.active = true;
          session.recipeId = fallbackRid;
          session.matchedRecipe = await lookupRecipeById(fallbackRid);
        }
      }
      if (!session.matchedRecipe) return;

      session.active = true;
      session.source = "extension";

      if (d.actionId > 0) {
        const czId = Data.resolveActionId("", Number(d.actionId));
        if (czId !== null) {
          recordAction(czId);
        }
      }

      session.extState = {
        step: Math.max(0, Number(d.step) || 0),
        progress: Math.max(0, Number(d.progress) || 0),
        quality: Math.max(0, Number(d.quality) || 0),
        durability: Number(d.durability) || 0,
        condition: Math.max(0, Math.min(10, Number(d.condition) || 0)),
      };

      // Brief delay so client CP / Buff effects reflect the newly received step packet.
      setTimeout(() => {
        adviseFromExtension();
      }, 60);
      return;
    }

    if (d.kind === "end" || d.kind === "cancel") {
      const completed = Boolean(
        d.kind === "end" &&
        session.matchedRecipe &&
        session.extState &&
        session.extState.progress >= session.matchedRecipe.progress
      );
      resetSession();
      if (completed) {
        renderDone(true);
      } else {
        renderIdle("等待制作");
      }
    }
  }

  function triggerRecompute() {
    session.lastFingerprint = "";
    if (session.source === "extension" && session.active && session.matchedRecipe && session.extState) {
      adviseFromExtension();
    } else if (Bridge.isAvailable()) {
      pollOnce(false);
    } else if (serverOnline) {
      runDemoTest();
    }
  }

  function bindEvents() {
    elBtnSettings.addEventListener("click", () => {
      const hidden = elDrawer.classList.toggle("hidden");
      elBtnSettings.classList.toggle("active", !hidden);
      if (!hidden) checkServerHealth();
    });

    elOptSpecialist.addEventListener("change", () => {
      settings.useSpecialist = elOptSpecialist.checked;
      saveSettings();
      triggerRecompute();
    });

    elOptStellar.addEventListener("change", () => {
      settings.useStellarSteadyHand = elOptStellar.checked;
      saveSettings();
      triggerRecompute();
    });

    elOptMiracle.addEventListener("change", () => {
      settings.useMaterialMiracle = elOptMiracle.checked;
      saveSettings();
      triggerRecompute();
    });

    elOptQualityTier.addEventListener("change", () => {
      const val = elOptQualityTier.value;
      if (session.isCollectable && hasValidCollectableTiers(session.collectabilityTiers)) {
        settings.collectableTier = val;
      } else {
        settings.qualityTier = val === "zero" ? "zero" : "max";
      }
      saveSettings();
      triggerRecompute();
    });

    elCfgCraft.addEventListener("change", () => {
      setProfileField(currentJobId, "craftsmanship", Math.max(1, Number(elCfgCraft.value) || 5400));
      session.lastFingerprint = "";
    });
    elCfgControl.addEventListener("change", () => {
      setProfileField(currentJobId, "control", Math.max(1, Number(elCfgControl.value) || 4900));
      session.lastFingerprint = "";
    });
    elCfgManip.addEventListener("change", () => {
      setProfileField(currentJobId, "manipulation", elCfgManip.checked);
      session.lastFingerprint = "";
    });
    elCfgSplend.addEventListener("change", () => {
      setProfileField(currentJobId, "splendorous_buff", elCfgSplend.checked);
      session.lastFingerprint = "";
    });
    elCfgSims.addEventListener("change", () => {
      settings.sims = Math.min(2048, Math.max(1, Number(elCfgSims.value) || 512));
      saveSettings();
    });
    elCfgStellarCharges.addEventListener("change", () => {
      settings.defaultStellarCharges = Math.min(4, Math.max(1, Number(elCfgStellarCharges.value) || 1));
      saveSettings();
      session.lastFingerprint = "";
    });
    elCfgServerUrl.addEventListener("change", () => {
      settings.serverUrl = elCfgServerUrl.value.trim() || "http://127.0.0.1:8765";
      saveSettings();
      session.lastFingerprint = "";
      checkServerHealth();
    });
    elCfgPollMs.addEventListener("change", () => {
      settings.pollMs = Math.min(2000, Math.max(100, Number(elCfgPollMs.value) || 250));
      saveSettings();
    });
    elCfgRecipeId.addEventListener("change", () => {
      settings.manualRecipeId = elCfgRecipeId.value.trim();
      saveSettings();
      session.recipeKey = "";
      session.lastFingerprint = "";
    });

    elBtnProbe.addEventListener("click", () => {
      runProbe();
    });
    if (elBtnCopyProbe) {
      elBtnCopyProbe.addEventListener("click", () => {
        copyProbeJson();
      });
    }
    elBtnDemo.addEventListener("click", () => runDemoTest());
    elBtnReset.addEventListener("click", () => {
      resetSession();
      renderIdle("等待制作");
      elDebugSummary.textContent = "会话已重置";
    });

    // ACT OverlayPlugin lock state.
    document.addEventListener("onOverlayStateUpdate", (e) => {
      document.body.classList.toggle("locked", Boolean(e.detail && e.detail.isLocked));
    });

    Bridge.addListener("ChangePrimaryPlayer", (ev) => {
      if (ev.charID) primaryPlayer.id = Number(ev.charID) || 0;
      if (ev.charName) primaryPlayer.name = String(ev.charName);
    });

    Bridge.addListener("LogLine", handleLogLine);
    Bridge.addListener("onCraftZeroEvent", handleCraftExtensionEvent);
  }

  function init() {
    syncSettingsUI();
    renderIdle("等待制作");
    bindEvents();
    Bridge.start();
    checkServerHealth();
    scheduleNextPoll(300);
  }

  init();
})();
