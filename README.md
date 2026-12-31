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

## 已知局限

- **必要品质配方没有单独建模。** 部分高难配方要求品质达到下限，不够时和耐久耗尽一样直接失败，例如“家用獭獭喷泉部件”和“魔法树建造用部件”。目前输入里没有这一项，模型分不出这类配方；训练奖励中“做完但品质不够”比耐久耗尽罚得轻很多；搜索的安全掩码只保留能保证做完的动作。因此这类配方上从不失败于耐久，却常因品质不够而失败。
- **搜索带来的提升有限。** 在高难配方上，512 次模拟比纯网络提升不多。训练时价值头没有学习搜索对局的结果（`exit_val_weight` 为 0）。
- **最多 128 步。** 训练和推理都在 128 步截断（不开 `long-crafts` 时为 80 步）。普通配方用不到这么多步；宇宙探索中低配装备的长工序会被截断。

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

- **CraftZero 主体源代码**：采用 [MIT License](LICENSE) 授权。
- **预训练模型权重与数据产物（如 `.safetensors`）**：采用 [CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans) 授权。
- **内置并改编的 Raphael 求解器组件（`raphael-sim`、`raphael-solver`）**：保留上游 [Apache License 2.0](LICENSE-RAPHAEL) 授权声明。
