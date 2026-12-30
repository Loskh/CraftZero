# CraftZero

**简体中文** | [English](README_EN.md)

CraftZero 是面向《最终幻想14》生产工序决策的研究项目：离散随机模拟器、纯网络策略/价值模型和随机树搜索（Chance-Node MCTS）。

权重地址：https://huggingface.co/Loskh/CraftZero

## 快速开始：构建核心库

CraftZero 以进程内核心库的形式提供（C ABI + C# 绑定），没有 HTTP 服务。需要支持 Rust 2024 edition 的工具链（1.85 或更新）。在仓库根目录构建：

```powershell
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

产物为 `inference/target/release/craftzero_inference.dll`（Linux 为 `libcraftzero_inference.so`）。`v8-tablefree-default` 构建默认使用无表模式，创建实例时只需给出权重路径：

```csharp
using var engine = CraftZero.Inference.FromOptionsJson("{\"model\":\"model.safetensors\"}");
Console.WriteLine(engine.InfoJson());
```

`InfoJson()` 应返回 `"schema": "cz-policy-v2"`、与模型页一致的 SHA-256、`"table_free": true` 和 `"max_steps": 128`。选项与请求格式见 [JSON 接口](docs/api.md)，C / C# 接入见[进程内推理](docs/native-inference.md)。库本身不写日志。

## 工作方式

1. 编码器把盘面、配装和球色转移分布编码成 128 维输入。编码不含步数余量和配方是否为专家配方。
2. 策略头给出 38 个动作的先验，独立的非线性价值网络估计达标率、剩余步数和品质比例。
3. Gumbel Sequential Halving MCTS 显式展开动作结果与球色分支。根节点不确定时放宽先验（`esc_soft`）。
4. 无表接管器寻找对所有随机分支都经过验证的收尾路线。找到后直接执行。

## 文档

- [复现指南](docs/reproduce.md)：用发布包评测，或从零训练
- [评测协议](docs/evaluation.md)
- [架构](docs/architecture.md)
- [JSON 接口](docs/api.md)
- [进程内推理（C / C#）](docs/native-inference.md)
- [V2 数据集](docs/dataset-v2.md)
- [模型说明](models/README.md)
- [v2r_xp04_nj025_750 训练配置](configs/v2r_xp04_nj025_750.yaml) · [快速检查配置](configs/v2r_xp04_nj025_750_smoke.yaml)

---

## 致谢（Acknowledgements）

CraftZero 的研究与实现得益于 FFXIV 生产社区的开源项目与实测数据，特此致谢：

- **[Raphael-rs](https://github.com/KonaeAkira/raphael-rs)**（KonaeAkira）：提供了高性能的 FFXIV 生产模拟内核与帕累托前沿求解器。本项目中的 `raphael-sim` 与 `raphael-solver` 基于其源码改编扩展，构成了精确上下界证书与确定性接管的基础。
- **[FFXIV Teamcraft](https://github.com/ffxiv-teamcraft/ffxiv-teamcraft)**（`@ffxiv-teamcraft/simulator`）：提供了权威的制作数值公式参考、状态转移回退逻辑以及模拟器一致性对拍基准。
- **[The precise odds of expert recipe conditions](https://www.reddit.com/r/ffxiv/comments/1sfzcwn/the_precise_odds_of_expert_recipe_conditions/)**（`r/ffxiv` 社区研究与公开数据集）：特别感谢作者对专家配方与宇宙探索任务球色概率分布的系统性实测与公开分享，为本项目的随机环境建模与校准提供了关键依据。

---

## 开源协议（Licenses）

- **CraftZero 主体源代码**：采用 [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) 授权。
- **预训练模型权重与数据产物（如 `.safetensors`）**：采用 [CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans) 授权。
- **内置并改编的 Raphael 求解器组件（`raphael-sim`、`raphael-solver`）**：保留上游 [Apache License 2.0](LICENSE-RAPHAEL) 授权声明（与 AGPL-3.0 兼容组合分发）。
