# CraftZero 进程内推理

C ABI 与 C# 绑定直接加载 `cz-policy-v2` 权重。构建目标为 x64。默认动态库只需模型权重，启用 `catalog` 后支持读取外部配方快照。原有 Python 用的 `craftzero_solver` 保持独立。

## 与 `craftzero-serve` 的区别

无表模式目前只在服务端提供。进程内接口没有 `--table-free`、`--uncertain-escape`、`--confident-budget`、`--low-value-threshold` 这些开关，并且始终构建 Raphael DP 表。需要无表部署时请使用 [HTTP 服务](serve-api.md)：

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-serve --features "long-crafts,v8-tablefree-default"
inference/target/release/craftzero-serve --table-free --model <path>/v2r_xp04_nj025_750.safetensors
```

服务端的 `--uncertain-escape`（在 `v8-tablefree-default` 构建中已默认开启）、`--confident-budget 64` 和 `--low-value-threshold 0.03` 见[参数表](serve-api.md)。无表预言机与 `TableFreeHandoff` 的原理见[架构说明](architecture.md#table-free-mode)。

## 构建与安装

在仓库根目录执行。Windows 产物位于 `inference/target/release/craftzero_inference.dll`，Linux 对应 `libcraftzero_inference.so`。

```powershell
# 冠军模型在 128 步上训练，使用 long-crafts
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features long-crafts

# 同时支持外部配方查询
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features catalog,long-crafts
```

不加 `long-crafts` 时步数上限为 80。上限由构建选项固定，切换权重不会改变上限。不同构建的文件名相同，请分目录保存（`--target-dir`）。

默认构建使用库的默认搜索设置。要在带表模式下启用服务端预设（地平线门控、设计变动直通、节点限额接管），可追加特性 `craftzero-search/v6-default`，即 B06 参考评测所用的预设。

## C# 接入

将 [CraftZero.cs](../inference/bindings/CraftZero.cs) 加入 x64 项目。在 Windows 上将 DLL 放在包含绑定的程序集旁，在 Linux 上将共享库目录加入 `LD_LIBRARY_PATH`。宿主负责将游戏数据转换为请求，并将已校验的本地权重路径传给引擎。

```csharp
using CraftZero;

using var engine = new Inference(args[0]);   // v2r_xp04_nj025_750.safetensors
var req = CzRequest.Create();
req.CraftId = 42;
req.Sims = 512;
req.Source = 1;
req.Stats = new CzStats { Craftsmanship = 5000, Control = 4500, MaxCp = 60, Level = 100, Manipulation = 1 };
req.State = new CzState { Step = 1, Cp = 60, Durability = 40 };
req.Recipe = new CzRecipe {
    RecipeId = 999999, RecipeLevel = 744, ConditionsFlag = 995, JobLevel = 100, IsExpert = 1,
    MaxQuality = 4000, MaxProgress = 5000, MaxDurability = 40,
    QualityModifier = 100, ProgressModifier = 100, ProgressDivider = 180, QualityDivider = 180
};
var advice = engine.Advise(req);
System.Console.WriteLine(advice.Action);
```

- `Sims` 是单步搜索预算，设为 0 时使用默认值 512。固定开局、确定性收尾或只剩一种安全选择时，实际模拟次数可以为 0。
- 对同一次制作复用引擎和 `CraftId`，在工作线程按步顺序调用。实际制作设 `Source = 0`，预演设 `Source = 1`。宿主显示结果前应核对制作和步数，避免采用过期建议。
- `Stats` 是最终属性，专家之证的加成已计入。协议不含图纸数量，专家默认按持有三张图纸处理。
- `RecipeLevel` 使用等级同步后的配方等级表行号。`IsCosmic` 取决于配方所属任务。配方记录初始次数，盘面记录剩余次数、增益持续时间与技能可用状态。
- `CzRequest.Create()` 默认目标为满品质，未观察到上一步动作。可通过 `TargetQuality` 指定收藏品目标品质，设为 0 时只完成进展。`ObservedAction` 和返回的 `Action` 使用 [CraftZero 动作编号](serve-api.md#action-id-reference-037)，其中 35 为宇宙稳手，37 为奇迹之材。

## 模型分发

通用 C# 绑定和动态库只加载本地文件。权重来源和校验值见[模型说明](../models/README.md)。

宿主实现在线更新时，应验证清单签名、版本和引擎兼容性，再核对权重大小和 SHA-256。下载或校验失败时保留原模型。等当前制作结束且所有推理调用完成后，再切换到新引擎。

### 发布兼容的新权重

每次发布使用新文件名和递增的整数版本。先用目标引擎验证权重，再用 OpenSSL 和发布私钥生成签名清单。私钥默认在发布者本机 `~/.config/craftzero/model-signing.pem`，请独立备份，勿提交或随包分发。更换密钥须同步更新客户端公钥。

```sh
python inference/scripts/sign_model.py /path/to/v2r_xp04_nj025_750.safetensors --version <N> --output models/manifest.json
```

仅兼容现有规则与模型协议的版本可直接更新。新的协议或制作规则需先发布适配的客户端。只支持 `cz-v4.1` 的旧客户端无法加载 `cz-policy-v2`。

## ABI v1

[C 头文件](../inference/include/craftzero.h) 使用默认对齐、C 调用约定、UTF-8 零结尾字符串。C# 封装使用 SafeHandle。调用会阻塞当前线程。每个实例独立持有模型和会话缓存。线程参数默认 1，0 表示使用全部核心。可选目录缓存最大 2048 MB。

- `cz_abi_version()` 返回 1。先用 `cz_create` 创建实例，再调用 `cz_advise`。结构体不经过 JSON。请求和输出在 x64 上分别是 136 和 24 字节。返回的 action 为 -1 时没有动作。
- `cz_advise_json` 可获取候选动作、模型评分和元数据。它复用 [HTTP 请求协议](serve-api.md)，额外要求显式传入正整数 `recipe.rlvl` 和布尔值 `recipe.is_cosmic`。
- `cz_lookup_json` 接受例如 `{"recipe_id":37391,"level":100}` 的过滤条件，返回 matches 和 total。需启用 catalog 并在创建时指定文件路径。即便加载了目录，推理仍直接使用传入的配方。
- 创建、查询和推理成功时返回空指针。失败时返回错误字符串。所有返回的错误和 JSON 字符串都由调用方用 `cz_string_free` 释放一次。所有调用结束后用 `cz_destroy` 释放句柄。后台线程池可能继续存活，DLL 应保留到进程退出。
- 使用可信权重和配方快照。调用方负责遵守指针、长度和生命周期约定。进程内推理与宿主共享内存及资源。

## 更新配方快照

构建不访问网络。HTTP 构建由 craftzero-data 的 embedded 特性压缩并嵌入仓库的 `data/raphael_catalog.json`。启用 `catalog` 的动态库可以读取同格式的外部 JSON。更新时可在仓库根目录运行以下命令。需要 Python 3.11 以上，无额外依赖。

```sh
python datagen/src/craftzero/catalog_gen.py --output data/raphael_catalog.next.json
```

生成工具从 XIVAPI v2 获取 Recipe、RecipeLevelTable、GathererCrafterLvAdjustTable 和 WKSMissionUnit。首个响应确定版本和 schema，后续请求固定这两个值。可用 `--version` 指定游戏数据版本。新文件的 source 字段记录来源。核对差异后再替换现有 JSON。此工具只更新推理配方目录，训练材料表需单独维护。

## 验证

```sh
cd inference
cargo test --locked -p craftzero-engine -p craftzero-core -p craftzero-data -p craftzero-inference -p craftzero-search -p craftzero-serve --features craftzero-inference/catalog
cargo build --locked --release -p craftzero-inference --features catalog,long-crafts
LD_LIBRARY_PATH="$PWD/target/release" dotnet run --project bindings/Smoke -- /path/to/v2r_xp04_nj025_750.safetensors ../data/raphael_catalog.json
```

默认 DLL 的冒烟测试省略第二个参数。Windows 先编译 Smoke，将 DLL 放在 Smoke 程序集旁再运行。若测试时已启动使用相同权重的全新 HTTP 实例，可传入第三个参数 `http://127.0.0.1:8765` 核对首次动作和配方计算结果。
