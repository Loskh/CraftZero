# Changelog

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
