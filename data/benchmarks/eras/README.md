# V2 的历史配方和配装输入

这份离线表只保留构造场景所需的事实和数值。它不包含其他求解器的权重、策略、轨迹、评分或胜率。

- [icexiv/craft-solver-bench 的固定数据](https://github.com/icexiv/craft-solver-bench/blob/0349f1a27705f255c2fc6bb7bb125ad0ff0df6ac/dataset/recipes_2x_to_7x.json)提供 56 个配方 ID、目标、任务技能及 18 套历史属性。[原许可](LICENSE-icexiv.txt)适用于引入的资料。原始文件的 SHA-256 为 `a05a73e8520825ccbe39925c28d248b1de4e7cdffa4a0d35e1f4523362d77c86`。
- [固定版本的英文 CSV](https://github.com/xivapi/ffxiv-datamining/tree/5d45773d35a859bf2ea25c20616554cb508bc5ae/csv/en)用于复核装备、食药和魔晶石。需要 Item、ItemAction、ItemFood、ItemLevel、BaseParam、Materia、MateriaGrade 七张表。脚本核对原始字节 SHA-256 和本项目目录中的职业、配方数值、准入门槛以及专家技能标志。
- 参考属性分成裸装、HQ 食物、HQ 药液三部分。食药加成按各自百分比向下取整并受上限限制。基准仅给出总属性，未提供每个孔位的镶嵌明细。保留上游配置用于同条件挑战，不能据此宣称所有属性都能用当前版本的 12 件装备重建。50 和 60 级的参考配置只有食物。70 级早期参考配置沿用上游的抹茶。
- 另外独立选出每个制作职业在 50、60、70、80、90 级的具体装备。50 级主手用不可禁断的工具，从 60 级起增加票装。逐件属性从 [crafting_inputs.json](../../crafting_inputs.json) 读取。镶嵌上限按 [xivgear 的计算顺序](https://github.com/xiv-gear-planner/gear-planner/blob/3515071d29985aae7e8fbd9ae795d546d72a2ef5/packages/xivmath/src/xivmath.ts#L647) 由物品等级、参数修正和部位系数得出。禁断孔是否可用读取各等级 MateriaGrade 的成功率。每件装备用序列保存，两个戒指分开计算。
- `../v1_manifest.json` 是公开 V1 原始 4,000 项训练场景及验证、测试、神速面板的完整清单。保留 V1 的基准配方、代码指纹和目标定义，避免与 V2 的场景混用。

使用 Python 3.11 以上，在项目根目录运行下列命令可以离线重建。默认写入 `data/benchmarks/eras/inputs.json`。若存在不同内容，脚本会拒绝覆盖。可用 `--out` 指向新文件。

```bash
uv run --no-sync python scripts/freeze_eras.py /path/to/csv/en /path/to/dataset/recipes_2x_to_7x.json
```

## 检查每道题和装备覆盖

[coverage.csv](coverage.csv) 逐题列出目标、数值组、V1 暴露情况、V2 归属、准入门槛、参考属性和可重建的装备。以下命令只读游戏数据及拆分表，输出文件须为新路径。

```bash
uv run --no-sync python scripts/era_coverage.py --out runs/check/coverage.csv
```

- `v1_highest_cp` 使用 V1 所有同级准入组合，包含允许的专家之证。无合格方案时留空，不能把空值当作 0 CP。
- `itemized_*` 只统计新增的 50–90 级逐件装备，不启用专家之证。按 CP、加工、作业降序展示一套代表配装。`itemized_cp_gap` 为参考 CP 减该配装 CP。负数表示逐件方案 CP 更高。`itemized_matches_or_exceeds_all` 在全部合法逐件组合上判断是否有同一套可同时达到三项属性。
- 原 36 道非满级题目现均有至少一套可准入的逐件方案，其中 28 道可达到参考 CP，23 道能用同一套方案达到或超过全部三项属性。余下 8 道的 CP 缺口为 50 级 1 道差 2、70 级 1 道差 1、80 级 6 道各差 14。此结果描述当前枚举范围，不能推出游戏中所有可能配装的上限。原始挑战仍用上游公布的完整属性。

### 未达到参考 CP 的 8 道题

[逐题上界](limits.json)和以下命令使用固定表中的 1,442 件装备，考虑所有不高于角色等级的同职业物品。按部位和孔位枚举，保留在作业、加工、CP 三项中至少一项可能更优的组合。为求上界，允许两个戒指重复、前面的孔留空。放宽这些限制只用于计算上界，不能把这种组合当作合法装备加入数据集。固定参考食药、不使用专家之证。

```bash
uv run --no-sync python scripts/era_limits.py /path/to/csv/en --out runs/check/limits.json
```

| 配方 | 参考 CP | 逐件方案 CP | 同食药条件下的上界 | 单列启用专家之证的逐件 CP |
|---|---:|---:|---|---:|
| 30887 | 405 | 403 | 作业 ≥ 451 且 CP ≥ 405 时，加工至多 405，准入需要 407 | 等级不足 |
| 33073 | 555 | 554 | 裸装 485，食药后 554 | 569 |
| 34415、34481、34473、34603、34611、34619 | 650 | 636 | 裸装 548，食药后 636 | 651 |

这些结论适用于冻结的物品表、12 部位、当前镶嵌规则及给定食药。没有推断历代版本的全部可行配装。专家之证同时改变技能和属性，统计时保持独立。保留原参考数值及其来源，原始配装与逐件配置分列报告。
