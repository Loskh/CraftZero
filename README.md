# CraftZero

**简体中文** | [English](README_EN.md)

CraftZero 是一个面向《最终幻想14》生产序贯决策的研究项目，结合了**校准离散随机模拟器**、**Raphael 确定性上下界证书**、**多配方条件化分解价值残差网络（ResNet-MLP）** 与 **Gumbel Sequential Halving 随机树搜索（Chance-Node MCTS）**，并由专家迭代（Expert Iteration, ExIt）驱动训练。

> [!NOTE]
> 在仓库根目录运行 `uv run craftzero run --config configs/smoke.yaml`，即可从无权重采数开始，验证训练、ExIt 回放、导出与 Rust 配对评测。完整步骤、数据来源和 512 搜索预算下的验收方法见[训练与复现指南](docs/training.md)。

---

## 算法架构与工作原理

FFXIV 的生产过程构成了典型的带约束有限步马尔可夫决策过程（Constrained Stochastic MDP）：状态转移包含非平稳的随机球色刷新、有成功率的动作以及限时增益机制。传统静态宏求解器难以应对庞大的随机分支空间，而纯神经网络策略缺乏硬性完结保证。CraftZero 采用**精确符号求解证书与神经引导随机树搜索协同**的双层决策架构：

```mermaid
flowchart TD
    State["当前状态 s_t<br/>(配方参数 · 工匠属性 · 进展/品质/耐久/CP/Buff/球色)"] --> Cert["符号精确求解与 O(1) 边界查表<br/>FinishSolver · QualityUpperBound · StepLowerBound"]
    Cert --> Mask["安全动作掩码 (Safety Masking)<br/>过滤后继无法保证推满进展的动作 → 安全动作集 A_safe(s_t)"]
    Mask --> Handoff{"严格确定性接管判定<br/>是否存在全分支稳过目标品质的路线<br/>或 |A_safe(s_t)| = 1？"}

    Handoff -- "是 (确定性区间)" --> Det["确定性最优策略接管<br/>直接执行零风险保底路线"]
    Handoff -- "否 (随机博弈区间)" --> MCTS["Gumbel Sequential Halving MCTS<br/>显式展开 Decision / Chance 节点"]

    subgraph SearchLoop["随机树搜索与神经符号叶节点评估"]
        MCTS --> Trans["校准离散随机状态转移模型<br/>动作成败分支 × 球色状态转移分布 + DAG 置换表 / 跨步树复用"]
        Trans --> Enc["神经符号特征编码器<br/>盘面状态 + 球色先验 + 叶节点 O(1) 符号上下界特征"]
        Enc --> Net["条件化残差网络 (ResNet-MLP)<br/>合法动作先验 π_θ + 分解价值头 (p_success, rem_steps, E[Q])"]
        Net --> MCTS
    end

    Det --> Act["输出当前步最优动作 a_t*"]
    MCTS --> Act
```

### 核心算法设计

1. **校准离散随机环境建模**
   精确对齐游戏内的整数截断进展/品质计算公式、跨职业统一制作动作、各球色状态的确定性与强制转移规则（如最高品质转低品质、好兆头转高品质、普通四球状态强制回退等）以及限时球色分布覆盖机制，并结合社区实测数据集按配方组校准专家与宇宙任务的球色转移先验。
2. **$O(1)$ 符号求解证书与严格接管（Symbolic Certificates & Strict Handoff）**
   扩展自 Raphael 的 `FinishSolver`、`QualityUpperBound` 与 `StepLowerBound` 精确动态规划表，在决策闭环中同时承担三项算法职责：
   - **安全掩码（Safety Masking）**：一步前瞻校验动作后继的 `can_finish` 证书，从根源上消除作业进展不足导致的失败（零炸锅硬约束）；
   - **神经符号特征注入**：将 $O(1)$ 查表所得的品质理论上界与最少剩余步数下界注入网络编码，提升跨配方与跨属性区间的价值估计泛化能力；
   - **严格接管（Strict Handoff）**：一旦证书证明当前盘面在最坏球色序列下仍可稳达目标品质，立即切入确定性最优序列收尾，避免无谓的随机博弈。
3. **多配方条件化分解价值网络（Decomposed-Value ResNet-MLP）**
   采用融合盘面特征、球色先验与符号边界的轻量残差 MLP 架构。不同于单一标量价值回归，网络在输出带协同抑制掩码的策略先验 $\pi_\theta$ 的同时，显式预测三路**分解价值头（Decomposed Value Heads）**：达标概率 `p_success`、预计剩余步数 `rem_steps` 与期望品质比 `expected_quality_ratio`，再结合步数惩罚合成为搜索效用值。
4. **Chance-Node Gumbel Sequential Halving 搜索**
   针对低模拟预算下的多动作随机分支问题，搜索层在根节点使用无放回 Gumbel-Top-$k$ 采样与 Sequential Halving 逐轮折半分配预算，树内显式区分玩家动作节点（Decision Nodes）与环境随机节点（动作成败 × 球色刷新 Chance Nodes），配合有向无环图（DAG）置换表消除不同工序到达同一盘面的重复评估，并在相邻步之间复用已探索子树。

关于纯 Rust SIMD 推理后端、Workspace Crate 划分与持久化求解表压缩缓存的工程细节，参见 [docs/architecture.md](docs/architecture.md)。

---

## 进程内推理（FFI）

[Hugging Face 模型仓库](https://huggingface.co/Loskh/CraftZero) 提供权重和签名清单。宿主负责下载和校验权重，将本地文件路径传给推理引擎。

通过 [C 接口](inference/include/craftzero.h) 或 [C# 绑定](inference/bindings/CraftZero.cs) 直接传入配方、角色属性和当前盘面。需要外部配方查询时可启用 `catalog` 特性。构建命令、数据更新和调用示例见 [动态库接入指南](docs/native-inference.md)。

## 推理服务与源码构建（`inference/`）

### Windows 独立可执行程序运行

从 [Releases](https://github.com/Loskh/CraftZero/releases) 获取预编译包 `craftzero-serve-win-x64.zip`（内置压缩配方目录，无 Python / PyTorch / CUDA 依赖），解压后保持可执行文件与 `.safetensors` 模型权重文件位于同一目录：

- `craftzero-serve-avx2.exe` — `x86-64-v3`（AVX2/FMA）+ PGO + fat LTO（推荐主流现代 CPU 使用）
- `craftzero-serve-avx512.exe` — `x86-64-v4`（AVX-512）+ PGO + fat LTO（适用于 AMD Zen 4/5 与支持 AVX-512 的 Intel CPU）
- `craftzero-serve.exe` — 通用 `x86-64` + PGO + fat LTO（兼容所有 64 位 CPU）

启动推理服务（默认监听 `http://127.0.0.1:8765`，持久化求解缓存默认位于 `<exe_dir>\cache\solver`）：

```powershell
.\craftzero-serve-avx2.exe
```

状态检查与内置目录查询：

```powershell
curl http://127.0.0.1:8765/health
curl "http://127.0.0.1:8765/recipes/lookup?recipe_id=36208"
```

完整的 `POST /advise` HTTP 协议定义、动作枚举对照表及命令行参数说明见 [docs/serve-api.md](docs/serve-api.md)。

### 从源码编译 Rust 推理引擎

```powershell
# 标准 Release 构建
cargo build --manifest-path inference/Cargo.toml --release -p craftzero-serve

# 多目标指令集 PGO + fat LTO 发行构建（需通过 rustup 安装 llvm-tools-preview）
powershell -NoProfile -ExecutionPolicy Bypass -File inference/scripts/build_release.ps1 -Targets generic,avx2,avx512
```

---

## 求解日志

`craftzero-serve` 默认按本地日期将请求与决策记录写入 `logs/serve/YYYY-MM-DD.jsonl`（路径相对于工作目录）。可通过 `--log-dir <路径>` 更改日志目录，或使用 `--no-log` 关闭文件记录。

- **正常请求记录**：每行对应一次 `POST /advise`。记录包含接收时间戳、模型元信息（名称、SHA-256、编码器与协议标识）、服务运行参数与规则版本、请求载荷、配方解析与校准结果（匹配来源、`rlvl`、基础进展/品质、球色表来源及下一步球色分布）、$O(1)$ 求解器边界、缓存命中与准备/求解耗时拆解、决策来源、实际目标品质及搜索预算。`response` 字段包含推荐动作、耗时、可用的模型分解评估头、候选动作列表与 `meta` 摘要；触发直接确定性收尾或已处于终局的请求不包含搜索评分。
- **异常与边界说明**：请求校验失败或求解异常（HTTP `422` / `500`）按真实状态码记录错误类型、错误消息与耗时。日志中可能包含预演类请求步骤，不能单凭日志直接推断实际执行的动作序列。日志文件不会自动清理。

---

## 致谢（Acknowledgements）

CraftZero 的研究与实现得益于 FFXIV 生产社区的开源项目与实测数据，特此致谢：

- **[Raphael-rs](https://github.com/KonaeAkira/raphael-rs)**（KonaeAkira）：提供了高性能的 FFXIV 生产模拟内核与帕累托前沿求解器。本项目中的 `raphael-sim` 与 `raphael-solver` 基于其源码改编扩展，构成了精确上下界证书与确定性接管的基础。
- **[FFXIV Teamcraft](https://github.com/ffxiv-teamcraft/ffxiv-teamcraft)**（`@ffxiv-teamcraft/simulator`）：提供了权威的制作数值公式参考、状态转移回退逻辑以及模拟器一致性对拍基准。
- **[The precise odds of expert recipe conditions](https://www.reddit.com/r/ffxiv/comments/1sfzcwn/the_precise_odds_of_expert_recipe_conditions/)**（`r/ffxiv` 社区研究与公开数据集）：特别感谢作者对各专家配方与宇宙探索任务球色概率分布的系统性实测与公开分享，为本项目的随机环境建模与校准提供了关键依据。

---

## 开源协议（Licenses）

- **CraftZero 主体源代码**：采用 [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) 授权。
- **预训练模型权重与数据产物（如 `.safetensors`）**：采用 [CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0 国际）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans) 授权。
- **内置并改编的 Raphael 求解器组件（`raphael-sim`、`raphael-solver`）**：保留上游 [Apache License 2.0](LICENSE-RAPHAEL) 授权声明（与 AGPL-3.0 兼容组合分发）。
