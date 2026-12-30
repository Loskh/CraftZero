# CraftZero

**简体中文** | [English](README_EN.md)

CraftZero 是面向《最终幻想14》生产工序决策的研究项目：离散随机模拟器、纯网络策略/价值模型和随机树搜索（Chance-Node MCTS）。

## V2 冠军模型：`v2r_xp04_nj025_750`

| 项目 | 值 |
| --- | --- |
| 协议 | `cz-policy-v2`：严格时齐的纯 MDP 编码（`x[15] = 0`，`x[57] = 0`） |
| 网络 | 固定 512×4，`value_hidden = 256`，约 236 万参数 |
| 步数上限 | 128 |
| 收尾 | 无表确定性接管（`table_free`），不构建 Raphael DP 表 |
| 权重 SHA-256 | `85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d` |

权重文件 `v2r_xp04_nj025_750.safetensors` 随发布包分发，不进入 git。来源与训练参数见 [lineage.json](docs/champion/lineage.json)。

## 快速开始：构建核心库

CraftZero 以进程内核心库的形式提供（C ABI + C# 绑定），没有 HTTP 服务。需要支持 Rust 2024 edition 的工具链（1.85 或更新）。在仓库根目录构建：

```powershell
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

产物为 `inference/target/release/craftzero_inference.dll`（Linux 为 `libcraftzero_inference.so`）。`v8-tablefree-default` 构建默认使用无表模式，创建实例时只需给出权重路径：

```csharp
using var engine = CraftZero.Inference.FromOptionsJson("{\"model\":\"v2r_xp04_nj025_750.safetensors\"}");
Console.WriteLine(engine.InfoJson());
```

`InfoJson()` 应返回 `"schema": "cz-policy-v2"`、上面的 SHA-256、`"table_free": true` 和 `"max_steps": 128`。选项与请求格式见 [JSON 接口](docs/api.md)，C / C# 接入见[进程内推理](docs/native-inference.md)。库本身不写日志。
## 结果

### 无表部署（619 项 Val，每项 16 个种子，共 9,904 局）

| 配置 | 达标局数 | 达标率 | 未完工 | 丢保底 |
| --- | ---: | ---: | ---: | ---: |
| Raphael 对照记录（[S23](docs/champion/val619_s23_raphael_parity.json)） | 9,690 | 97.839% | 21 | 0 |
| 无表 `esc_soft`（[S21](docs/champion/val619_s21_zero_table.json)） | 9,690 | 97.839% | 21 | 0 |
| 无表 `esc_soft_fast` | 9,686 | 97.799% | 20 | 0 |

- 无表与对照记录的净胜局差为 0。
- `esc_soft_fast` 的模拟次数比此前 v2h 带表服务预设少 32.9%。
- 冷启动对比（[记录](docs/champion/cold5_zero_table_bench.json)）：4.09 秒对 31.79 秒（快 7.8 倍），峰值内存 112.5 MiB 对 1,433.5 MiB（省 12.7 倍）。
- 常驻库实例内存约 25 MiB。Raphael DP 表在大面板评测中使进程占用达 3–5 GiB。

### 四面板正式验收（B07：冠军零表引擎）

冠军模型 `v2r_xp04_nj025_750` 使用零表预设（`v8-tablefree-default`，不构建 Raphael DP 表）完成全部四面板正式配对验收（每项 300 个配对种子，512 次模拟，128 步，完整数据见 [b07_summary_all4.json](docs/champion/b07_summary_all4.json)）：

| 面板 | 场景 | 纯网 / 512 宏平均 | B07 达标局数（逐局率） | 对 V1 基线 `exit44_soup` | 对带表上一代 `B06` | 未完工 / 丢保底 | 耗时 / 峰值内存（对比 `B06`） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `val_7x`（三轴等权） | 18 | 96.61% / **97.31%** | 5,259 / 5,400（97.39%） | **+4.13 pp** (+234 胜) | −0.08 pp (+1 胜) | **0 / 0** | 895s / 708 MB（省 57% 耗时，内存降 4.6×） |
| `test_eye` | 10 | 100.00% / **100.00%** | 3,000 / 3,000（100.00%） | +0.00 pp (+0 胜) | +0.00 pp (+0 胜) | **0 / 0** | 0.1s / 24 MB |
| `test_hard`（18 装备档） | 54 | **18/18 档全胜基线** | **12,052 / 16,200**（74.40%） | **+2,317 净胜**（0 负差档） | **+99 净胜** | **0 / 0** | 4,201s / 1,144 MB（内存降 2.4×） |
| `test`（全量 682 项） | 682 | 96.98% / **97.52%** | **199,622 / 204,600**（97.57%） | **+2.41 pp** (+4,734 胜) | **+0.04 pp** (+82 胜) | **0 / 0** | 12,196s / 1,026 MB（省 33% 耗时，内存降 4.6×） |

- 四面板合计 229,200 局实战：**0 未完工、0 丢保底**；全程免 Raphael 建表，总耗时由带表 `B06` 的 7 小时 04 分降至 **4 小时 48 分**，峰值进程内存由 4,720 MB 降至 **1,144 MB（降 4.1×）**，且四面板累计反超带表 `B06` **+182 胜**。
- 完整 18 档 `test_hard`、规范切片（`expert_recipe` / `use_delineations` / `GoodOmen`）与 95% 置信区间见[评测协议](docs/evaluation.md)。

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
- [冠军配置](configs/champion_v2.yaml) · [快速检查配置](configs/champion_v2_smoke.yaml)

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
