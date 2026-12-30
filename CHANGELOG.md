# Changelog

## Unreleased

### 升级说明

移除 HTTP 模式。CraftZero 只以进程内核心库（`craftzero-inference`，C ABI v3 + C# 绑定）的形式提供。用 `--features "catalog,long-crafts,v8-tablefree-default"` 构建库，再以 `cz_create_json`（C# 为 `Inference.FromOptionsJson`）创建实例。该构建默认开启无表模式。原服务端参数对应 JSON 选项，见 [JSON 接口](docs/api.md)。

### 新增

- `cz_create_json`：用 JSON 选项创建实例，支持 `table_free`、`table_free_nodes`、`uncertain_escape`、`confident_budget`、`low_value_threshold` 等此前只有服务端才有的参数。
- `cz_info_json`：返回模型元数据、解析后的选项和状态，替代 `/health`。
- `cz_reset`（ABI v3，C# 为 `Inference.Reset()`）：清空全部搜索树、已准备的配方场景和后台探测，并重置随机数。之后的回答与新建实例一致，不重新加载模型。
- `cz_trace`（ABI v3，C# 为 `Inference.Trace()`）：把 `cz_advise_json` 调用按制作记录为可重放的 JSON Lines。每个新 `craft_id` 先重置实例，再写一个新文件，只保留最新的若干个。每行只记录与上一次相比变化的部分。格式见[进程内推理](docs/native-inference.md#记录格式)。

### 变更

- 主体源代码的授权由 AGPL-3.0 改为 MIT。模型权重与数据产物仍为 CC BY-NC-SA 4.0，Raphael 组件仍为 Apache-2.0。

### 移除

- `craftzero-serve`（HTTP 接口、JSONL 日志）及 Python 的 `craftzero serve` 子命令和 FastAPI、uvicorn、pydantic 依赖。
- `docs/serve-api.md` 改为 `docs/api.md`。

### English

The HTTP mode is gone. CraftZero ships only as the in-process `craftzero-inference` core library (C ABI v3 and the C# binding). Build it with `--features "catalog,long-crafts,v8-tablefree-default"` and create instances with `cz_create_json` (`Inference.FromOptionsJson` in C#); that build defaults to table-free mode. New `cz_create_json` options replace the former server flags and `cz_info_json` replaces `/health`. ABI v3 adds `cz_reset` (`Inference.Reset()` in C#), which returns a handle to its freshly created state without reloading the model, and `cz_trace` (`Inference.Trace()`), which records each craft's `cz_advise_json` calls as a replayable JSON Lines file of per-call changes, resets the handle at each new `craft_id` and keeps only the newest files. Removed `craftzero-serve`, the Python `craftzero serve` command and its FastAPI, uvicorn and pydantic dependencies. `docs/serve-api.md` is now `docs/api.md`. CraftZero source is now under the MIT License instead of AGPL-3.0; model weights and data stay under CC BY-NC-SA 4.0 and Raphael components under Apache-2.0.

## [2.0.0](https://github.com/Loskh/CraftZero/compare/v1.1.1...v2.0.0) — 2026-12-30

### 升级说明

模型换为 `v2r_xp04_nj025_750`（`cz-policy-v2`，512×4，128 步）。服务端需用 `--features "long-crafts,v8-tablefree-default"` 重新构建，并在运行时传入 `--table-free` 和 `--model`。不传 `--model` 时仍只查找 V1 的 `exit44_soup.safetensors`。

### 新增

- `cz-policy-v2`：严格时齐的纯 MDP 编码，独立的非线性价值网络。
- 无表部署：不构建 Raphael DP 表的确定性接管；不确定根节点的先验放宽（`esc_soft`）；可选的预算控制参数。
- 训练配置 `configs/v2r_xp04_nj025_750.yaml`、快速检查配置、复现指南与四面板评测协议。

### 移除

- `craftzero reproduce` 子命令及 V1 的训练配置与训练文档。

### English

The model is now `v2r_xp04_nj025_750` (`cz-policy-v2`, 512×4, 128 steps). Rebuild the server with `--features "long-crafts,v8-tablefree-default"` and pass both `--table-free` and `--model` at runtime; without `--model` the server still looks only for the V1 `exit44_soup.safetensors`.

This release adds the time-homogeneous pure-MDP `cz-policy-v2` schema, table-free deterministic handoff without Raphael DP tables, gated uncertain-root prior escape (`esc_soft`), optional budget controls, training and smoke configs, a reproduction guide and a four-panel evaluation protocol. It removes the `craftzero reproduce` subcommand and the V1 training configs and guides.

## [1.1.1](https://github.com/Loskh/CraftZero/compare/v1.1.0...v1.1.1) — 2026-12-27

### 升级说明

退出 ACT 和推理服务，解压 `craftzero-serve-win-x64.zip`，替换原来的 `CraftZeroExtension.dll` 和所用的服务端程序，再重新启动。**只更新服务端不会修复球色滞后。** 模型权重未变。

### 修复

- ACT 插件现在读取动作执行后的当前球色，修复高品质结束后仍推荐「秘诀」等滞后一步的问题。正式版不写入临时球色诊断日志。
- 确定性收尾按最少步数生成动作序列，避免低耐久时反复推荐「崇敬」和「俭约」，减少不必要的修复动作。

### 其他变更

- 增加收尾回归测试和 `val7x` 基准用例，移除发布构建对旧版 parity 测试向量的依赖。
- 更新中英文说明。主体代码采用 AGPL-3.0，模型权重与数据产物采用 CC BY-NC-SA 4.0，Raphael 组件保留 Apache-2.0 授权。

### English

Update both `CraftZeroExtension.dll` and your server executable, then restart ACT and the server. The model is unchanged. The extension now reads the current condition after each action, preventing stale recommendations such as Tricks of the Trade after Good expires. The server now constructs minimum-step deterministic finishes to avoid low-durability buff loops and unnecessary repairs.

This release also adds `val7x` benchmark cases and finish regression tests. CraftZero source is now under AGPL-3.0; model weights and data are under CC BY-NC-SA 4.0. Raphael components remain under Apache-2.0.
