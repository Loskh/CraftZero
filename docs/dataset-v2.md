# V2 数据集与评测面板

[English](dataset-v2-en.md) · [数据来源与许可](../data/benchmarks/eras/README.md) · [逐题配装与归属](../data/benchmarks/eras/coverage.csv) · [评测协议](evaluation.md) · [复现指南](reproduce.md)

V2 在 Train、Val、Test 和 Test Hard 内加入历史等级上限的同级配方、装备与技能组合。

## 生成和核查

在仓库根目录运行，均无需模型或 GPU。第一条命令编译 Rust 模拟器和 FFI。

```bash
uv run --no-sync craftzero prepare --out runs/check-v2
uv run --no-sync craftzero scenarios --dataset v2 --out runs/check-v2/cases
uv run --no-sync python scripts/freeze_v2.py --out runs/check-v2/recomputed.json
uv run --no-sync python scripts/era_coverage.py --out runs/check-v2/coverage.csv
cmp runs/check-v2/recomputed.json data/benchmarks/v2_manifest.json
cmp runs/check-v2/coverage.csv data/benchmarks/eras/coverage.csv
```

两条 `cmp` 应无输出（PowerShell 可用 `Get-FileHash` 比较）。[冻结清单](../data/benchmarks/v2_manifest.json)的文件 SHA-256 为 `d0300413aedec5dd4ea8dfa3aff537c1e6ff9b856a59157992f766096a4edbdb`。生成的 `cases/manifest.json` 中 `freeze` 字段为 `ec30f6dbb033b7b42ed842cb56f04bfbf0ec8fc67c13fb56512129f2e00927a0`，这是清单内容的规范化摘要。

## 冻结与划分不变量

- `scenarios` 和 `split` 默认使用 V2。V2 固定种子 2026，不能通过减小 count 生成缩小版的正式划分。任何划分、目标或输入差异都会终止生成。
- V1 训练过的部分配方在 V2 中转为留出。V2 的正式训练从随机参数开始，续训只用同一划分的父模型。即使两批样本没有重复配方，跨划分的父模型和回放数据也会被拒绝。
- V1 的固定面板继续单独保存。旧配置显式指定 `dataset: v1`，用 `--dataset v1 --count 4000 --seed 2026` 可重建 V1 场景。
- 每个 V1 评测数组都是 V2 对应数组的原样前缀。

| 集合 | V1 | V2 | V2 新内容 |
|---|---:|---:|---|
| Train | 4,000 | 6,000 | 4,000 个名额在新划分中重新采样，另加 2,000 个同级模板 |
| Val | 429 | 619 | 190 个历史和满级配装、目标组合 |
| Test | 501 | 682 | 181 个历史和满级配装、目标组合 |
| Test Hard | 30 | 54 | 80 和 90 级各 2 个专家组 × 6 档 |
| Val Eye / Test Eye | 8 / 10 | 8 / 10 | 原样保留 |
| val_7x | 18 | 18 | 原样保留，独立验收 |

场景数在展开各目标后计数。同一配方的不同品质目标需要独立决策。Test Hard 在 Test 中有 14 个相同的模拟器输入，两项分开统计。Test 含 4 个历史保留组的 18 个新配置，与 val_7x 没有完全相同的输入。不得将不同面板相加计算总成绩。

## 划分与配装

- 按数值签名把职业变体、目标、初始品质和配装归入同一组。所有 V1 留出组不动。按等级和专家类别从原训练侧再留出 9 组，其中 3 组进入 Val，6 组进入 Test。最终 478 个训练组、68 个验证组、71 个测试组、20 个历史保留组。6,000 个模板实际使用 336 个训练组，共 4,982 个不同输入。已知配方的配装泛化测试单列，96 个留出配装全部从训练排除。
- `icexiv/craft-solver-bench` 的 56 份配方配置来自 55 个数值组。27 份进入 Train、13 份进入 Val、16 份进入 Test，详见[清单](../data/benchmarks/eras/coverage.csv)。Test 中 23 个新增场景、Test Hard 中 18 个新增场景的组曾在 V1 训练中出现。旧权重即便在新配置上达到高分，也不能算作没有见过这些组。
- 取上游公布的配方、满级总属性、食药和目标，不引入其他模型、动作、训练轨迹或排名。品质门槛采用游戏表格的实际值。对上游另外要求满品质的 7 道宇宙题，保留单独的 `benchmark_full` 目标。评测保留本项目原有的交纳线。技能及环境沿用 CraftZero 规则。36992、38200 在上游记录的素材奇迹次数分别为 2、4，当前模拟器仅表达开局可用一次，原次数保存在 `reference_duty`。成绩不可直接横比第三方排行榜。
- 50–90 级为八职业分别构造 12 个部位，验证职业、等级、唯一戒指、魔晶石等级、部位上限、禁断孔和最终作业与加工门槛。逐件可回放的方案标为 `items`，只有上游汇总属性的方案标为 `reported`。逐件方案让 36 道非满级题均有可准入配装，28 道可达到上游 CP。完整上游配置也按其原值保留，禁止为过门槛抬属性。[8 道差额的单独核查](../data/benchmarks/eras/README.md#未达到参考-cp-的-8-道题)显示，按当前装备表和原食药且不用专家之证时，即使放宽重复戒指和跳孔限制也无法同时满足原 CP 及准入。
- [新增采样方案](../configs/sampling_v2.yaml)为 50、60、70、80、90、100 级各增加 140、180、180、525、575、400 项，其中 80、90、100 级同级专家分别增加 350、400、300 项。加入的 2,000 项中，826 项为汇总配置，1,174 项为逐件方案。权重是设计比例，按合法组合重分配。80 级 Test Hard 的第一档使用廉价禁断加食物，无食物时加工低于门槛。

## 报告分组

`test` 面板的 `primary` 是原未见组的低配、普通配等权宏平均。`v1_core` 保留原 501 个场景，`era` 单列新增配置，`test_all` 包含全部 682 项。`icexiv` 是 Test 中的 16 份原配置，`same_level_expert` 是新增同级专家，`all_same_level_expert` 是完整 Test 的同级专家。Test Hard 按实际装备分 18 档。验收步骤见[评测协议](evaluation.md)。
