# 从零训练与配对验收

[English](training-en.md) · [配置文件](../configs/) · [架构](architecture.md)

第一阶段复现 Raphael 辅助的训练流程。初始数据只来自当前模拟器、Raphael 和基于其查表结果的启发式搜索。后续可以显式指定本流程生成的网络继续采数。训练和回放不读取旧教师轨迹、旧检查点或冠军。模型选择、晋级、权重平均与发布由使用者决定。纯 AlphaZero 自博弈留到后续阶段。

## 先跑小规模验证

在公开仓库根目录执行。需要 uv、Python 3.11 或更高版本、支持 Rust 2024 edition 的稳定工具链和本平台编译工具。首次安装 Python 与 Cargo 依赖需要联网。配方、装备、品质目标和 Rust 求解器源码已随仓库提供。

```bash
uv sync --locked
uv run craftzero run --config configs/smoke.yaml
```

打开 `runs/smoke/report/report.md`。示例固定指定两个单轮检查点，运行双进程无权重采数、逐步重放、从零训练、ExIt 采数、混合回放、续训、导出及两组 Rust 配对评测。其中一组使用三个新验证场景，另一组用历史配方 36208 触发实际搜索。每场景仅两个种子，日志中的 512 是每次搜索预算。确定性接管时搜索次数可以为零。样例验证程序连通性，不能用于判定模型强度。

默认锁文件在 Linux 和 Windows 安装 CPU 版 PyTorch。GPU 机器可在同步后给项目环境安装与驱动匹配的 CUDA 版 PyTorch，之后用 `uv run --no-sync craftzero ...` 保留所选版本。训练的 `device: auto`、神经采数的 `infer_device: auto` 在 CUDA 可用时使用 GPU。采数的 `workers` 为 CPU 进程数，多个进程可共用一个 GPU 推理服务。高等级专家配方的求解表较大，内存有限时先用一个进程。

## 正式运行

```bash
uv run craftzero run --config configs/bootstrap.yaml
```

默认生成 4,000 个训练场景，每场景采 4 局，另取 65 个验证组制作开发集，训练 16 轮。检查 `runs/bootstrap/report/` 与 `runs/bootstrap/checkpoints/epoch-*.pt`。开发集仅用于记录损失、动作一致率、校准误差、步数与品质误差，绝不进入训练缓冲区。每轮都保存模型、优化器、学习率调度器及历史记录。

| 配置 | 输入与产物 |
| --- | --- |
| [bootstrap.yaml](../configs/bootstrap.yaml) | 无权重起步。启发式教师默认 96 次模拟，训练随机初始化的网络 |
| [teacher.yaml](../configs/teacher.yaml) | 将两个 `model: null` 填为外部指定的本次训练检查点。以神经教师、Raphael 和 128 次模拟重新采数，再续训 |
| [train_v4.yaml](../configs/train_v4.yaml) | 一轮 ExIt。填入采数和训练的父模型，列出固定教师集及由旧到新的回放目录。使用 512 次模拟和显式的探索配置 |
| [acceptance.yaml](../configs/acceptance.yaml) | 将 `models: &models null` 中的 `null` 换成 `[冠军.safetensors, 候选.pt]`，同一列表会用于全部验收面板 |

建议复制配置到本地后修改。执行 `uv run craftzero run --config 配置路径`，需要指定模型的步骤若仍为空，流程会在该步骤前停止并提示。配置内的路径都相对仓库根目录。下一轮 ExIt 使用新的输出目录和种子，可在 `sources` 中保留多轮。默认教师占总行数的 30%，从固定集无放回抽样。每早一轮的回放损失权重乘 0.75，开发集沿用固定教师集。教师样本不足时降低比例或增加新采集的教师数据。

也可以逐步运行。以下命令中的第 1 轮只是显式指定检查点的写法。

```bash
uv run craftzero prepare --out runs/bootstrap
uv run craftzero split --out runs/bootstrap/cases
uv run craftzero scenarios --config configs/bootstrap.yaml
uv run craftzero generate --config configs/bootstrap.yaml
uv run craftzero dataset --config configs/bootstrap.yaml
uv run craftzero train --config configs/bootstrap.yaml
uv run craftzero report --config configs/bootstrap.yaml

uv run craftzero scenarios --config configs/teacher.yaml
uv run craftzero generate --config configs/teacher.yaml --model runs/bootstrap/checkpoints/epoch-001.pt
uv run craftzero dataset --config configs/teacher.yaml
uv run craftzero train --config configs/teacher.yaml --model runs/bootstrap/checkpoints/epoch-001.pt
uv run craftzero scenarios --config configs/train_v4.yaml
uv run craftzero generate --config configs/train_v4.yaml --model runs/teacher/checkpoints/epoch-001.pt
uv run craftzero dataset --config configs/train_v4.yaml
uv run craftzero mix --config configs/train_v4.yaml
uv run craftzero train --config configs/train_v4.yaml --model runs/teacher/checkpoints/epoch-001.pt
uv run craftzero report --config configs/train_v4.yaml
uv run craftzero export --model runs/round01/checkpoints/epoch-001.pt --out runs/round01/candidate.safetensors
```

独立子命令可用 `--help` 查看参数，用 `--config` 时该类步骤必须唯一，命令行参数覆盖配置。无配置训练需传 `--scratch` 或 `--model`。导出仅保留 fp32 张量和元数据，回读检查每个权重。使用当前代码的 `.pt` 继续训练，发布用的 `.safetensors` 只做推理和评测。

## 数据如何冻结

- [离线输入表](../data/crafting_inputs.json) 对应 [ffxiv-datamining 的固定版本](https://github.com/xivapi/ffxiv-datamining/tree/5d45773d35a859bf2ea25c20616554cb508bc5ae/csv/en)。日常运行无需访问外部表。重建时在该版本保留原始 CSV 字节和换行符，执行 `uv run python scripts/freeze_data.py /path/to/ffxiv-datamining/csv/en`，脚本检查来源哈希和配方产物 ID。
- 13,892 个配方中有 9,727 个满品质目标、200 个指定品质、1,060 个收藏价值表目标、664 个宇宙任务百分比目标。其余 2,241 个只测试完工规则。收藏价值乘 10，任务百分比按当前配方品质上限向上取整。132 个配方缺少至少一档，其中 12 个没有可用档位。只抽取已知且可达的档位，缺项记录在 `split.json`。普通可 HQ 配方取满品质，收藏品训练一、二、三档权重为 15/25/60。评测对每个可用目标重新决策。
- 固定种子 2026，588 个非同步数值签名与 49 个等级同步模板分成训练 487 组、验证 65 组、测试 65 组、历史 20 组。训练分区含 370 个有可用品质目标的组。职业变体、初始品质及不同档位留在同一侧。同步模板按实际角色等级计算。改变场景种子不会改变分区及评测面板。
- [采样规则](../configs/sampling.yaml) 的权重是设计目标。每 4,000 场按满级、90–99、50–89、1–49、等级同步和安全神速技巧分别抽 2,600、600、400、120、200、80 场。初始品质以 70% 概率取零，其余仅采用材料可达值，专家配方固定为零。25% 场景扰动合法球色分布。神速技巧须首步、等级至少 80、等级差至少 10、非专家、CP 允许且可安全收尾。重复收尾不做策略示范。
- 满级按票装、混搭、安全孔、低成本禁断、高配分层，目标比例 35/25/25/10/5。练级装和混搭从实际部位组合，带镶嵌的档位采用 [已核验面板](../configs/player_gear_profiles.yaml)。无食药、仅食物、食药双开权重 70/25/5。先计算最终属性、筛选作业与加工门槛和专家要求，再从合法候选重分配。实际分布与缺档见 `manifest.json`、`distribution.csv`。
- 验证和测试各 303 个基础场景，含 65 个未见组各三档装备、24 个已知组各两套留出装备、36 个球色变化与 24 个特殊机制样本。展开品质档位后分别为 429、501 场。低、普通、高配共享配方、初始品质及环境流。独立的神速技巧专项各 8 个基础场景。小批次训练可能还没覆盖某些已知组，可检查 `unseen_gear_groups`。

## 验收与报表

先在开发阶段使用验证集。锁定候选后再运行正式验收，第一项模型是配对差值的参考。下例中冠军文件由评测者提供。

```bash
uv run craftzero evaluate --panel val --scenarios runs/bootstrap/cases --models runs/round01/candidate.safetensors --threads 0 --out runs/round01/val
uv run craftzero evaluate --panel val_7x --models exit44_soup.safetensors runs/round01/candidate.safetensors --sims 512 --seeds 300 --threads 0 --out runs/round01/paired
```

- 用同一 Rust 可执行文件运行纯网和实战。纯网按合法动作先验贪心，保留模型输入的 Raphael 查表特征。实战使用证书、接管和 MCTS。环境随机数与搜索分开，每次决策消耗固定的两个环境随机数。验证默认 64 个种子，测试与历史面板默认 300 个。正式预算 512。线程参数 0 使用可用核心，1 为串行。
- 冠军复测看 `val_7x` 的 18 个冻结场景，按配方、装备、分布三轴宏平均得到 `historical`。人工核对候选的实战宏平均不低于冠军、炸锅数和丢保底数均为零。另有 `history` 八场回归测试。历史目标保持原值，不参与新数据采样。
- 通用 `val` 和 `test` 面板的 `primary` 只含未见组的低配和普通配，每组内目标与两档装备等权，再对组取宏平均。高配、神速技巧、留出装备和机制分别报告。实战的 `guaranteed` 表示开局持有已验证路线或局中实际触发确定性接管或收尾，`lost` 为其中未达标的局数。没有保底样本时丢保底率为空。
- `summary.csv` 和 `cases.csv` 提供达标、满品质、降至一档或二档、炸锅、丢保底、完工与达标各自的平均步数和搜索统计。相对参考模型的达标率差值以配对环境种子自助重采样 2,000 次估计 95% 区间。原始逐种子记录见 `model-*.jsonl`。使用 `--limit` 的输出会标记为小样本。
- `report` 将各目录的清单、分布、回放、逐轮指标和实战结果汇总为 Markdown、JSON 与 CSV。所有检查点都保留，代码不生成最佳模型，不自动更换冠军。

### 满级高难专项

候选锁定后可单独运行 [`test_hard` 的 30 个冻结场景](../data/benchmarks/test_hard_v1.json)。它复用 `test` 的 5 个留出配方组，结果单列，合并统计会重复计算配方。无需生成 `--scenarios`。

```bash
uv run craftzero evaluate --panel test_hard --models exit44_soup.safetensors runs/round01/candidate.safetensors --sims 512 --seeds 300 --threads 0 --out runs/round01/test_hard
```

每组使用同一条 100 级非同步刻木匠配方。角色 100 级，零初始品质，不使用特殊开局。普通 HQ 取满品质，收藏品只测第三档，有明确任务要求时取实际要求。每件装备最低 i690，各档单独核验作业与加工准入。

报表只按装备档位汇总。每档对五个配方组等权，分别报告纯网与实战。下表为 `exit44_soup` 的实测基线，每档每种模式 1,500 局。实战搜索预算 512，环境种子 0–299。六档实战均为零炸锅、零丢保底。

| 报表分组 | 装备 | 作业 / 加工 / CP | 纯网达标率 | 实战达标率 |
| --- | --- | --- | ---: | ---: |
| `i690` | 全套 i690，安全孔 | 4760 / 4405 / 580 | 21.07% | 36.20% |
| `i720_690` | i720 主副手和防具，i690 饰品，安全孔 | 5210 / 4705 / 581 | 24.07% | 43.40% |
| `i720_750_unmelded` | i720 主副手和防具，i750 饰品，无镶嵌 | 5120 / 4565 / 550 | 21.13% | 35.13% |
| `i720_750` | i720 主副手和防具，i750 饰品，安全孔 | 5252 / 4749 / 599 | 23.40% | 47.53% |
| `i750` | 全套 i750，安全孔 | 5536 / 4992 / 599 | 24.87% | 52.40% |
| `i750_bis_plus` | i750 满禁断 BiS、HQ 食药、专家之证 | 5981 / 5481 / 787 | 58.27% | 98.47% |

前五档无食药、无专家之证。第六档沿用通用测试集的 `p73_bis_tc` 配装，启用 `ceviche_hq`、`cunning_hq` 和专家之证。与 i750 安全孔档的差值包含这些增益。

筛选时以 `val_7x` 为参照。要求 i690 的静态负荷（进展需求 / 基础作业量 + 剩余目标品质 / 基础加工量）至少达到中位数 82.58，耐久不超过上四分位数 70。前五档 CP 不超过下四分位数 610.25。BiS 用同一批配方、品质目标和环境种子做高配对照。用 `uv run python -m craftzero.benchmarks` 可重建冻结文件。已有 25 场景的输出目录保留原样，复测时请使用新目录。

## 中断恢复与检查

重新执行相同命令会核对来源、分片、数据集、训练配置及检查点指纹，复用完整分片、最近完成的轮次和已完成的逐场景评测。数据编译会按原种子逐步复算状态、动作合法性、概率、终局与保底证书。规则、模拟器、生成器、训练代码、输入表或数据发生变更时使用新目录重建，避免跨版本混入旧标签。保留相同工具链与硬件可减少数值和求解超时差异，固定随机种子不能保证跨设备逐位一致。

```bash
uv run pytest -q
cargo test --release --locked --manifest-path inference/Cargo.toml -p craftzero-bench -p craftzero-core -p craftzero-search
```
