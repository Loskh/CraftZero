# CraftZero 进程内推理

构建目标为 x64。默认动态库只需模型权重。启用 `catalog` 后支持读取外部配方快照。两种构建的文件名相同，请分目录保存。原有 Python 用的 `craftzero_solver` 保持独立。

## 构建与安装

在仓库根目录执行。Windows 产物位于 `inference/target/release/craftzero_inference.dll`，Linux 对应 `libcraftzero_inference.so`。

```powershell
# 宿主提供配方数据
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference

# 外部配方查询（生成同名 DLL）
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features catalog
```

## C# 接入

将 [CraftZero.cs](../inference/bindings/CraftZero.cs) 加入 x64 项目。在 Windows 上将 DLL 放在包含绑定的程序集旁，在 Linux 上将共享库目录加入 `LD_LIBRARY_PATH`。宿主负责将游戏数据转换为请求，并将已校验的本地权重路径传给引擎。

以下控制台示例从第一个参数读取权重路径，使用示例盘面预演一步。完整测试见 [Smoke](../inference/bindings/Smoke/Program.cs)。

```csharp
using CraftZero;

using var engine = new Inference(args[0]);
var req = CzRequest.Create();
req.CraftId = 42;
req.Sims = 8;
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

- 对同一次制作复用引擎和 `CraftId`，在工作线程按步顺序调用。实际制作设 `Source = 0`，预演设 `Source = 1`。宿主显示结果前应核对制作和步数，避免采用过期建议。
- `RecipeLevel` 使用等级同步后的配方等级表行号。`IsCosmic` 取决于配方所属任务，宇宙稳手次数为零的配方也可能属于宇宙探索。配方记录初始次数，盘面记录剩余次数、增益持续时间与技能可用状态。
- `CzRequest.Create()` 默认目标为满品质，未观察到上一步动作。可通过 `TargetQuality` 指定收藏品目标品质，设为 0 时只完成进展。`ObservedAction` 和返回的 `Action` 使用 [CraftZero 动作编号](serve-api.md)，其中 35 为宇宙稳手，37 为奇迹之材。

## 模型分发

[Hugging Face 模型仓库](https://huggingface.co/Loskh/CraftZero) 提供权重和签名清单。通用 C# 绑定和动态库只加载本地文件。CraftimizerCN 在插件仓库中维护 Lumina 适配、在线更新、[镜像回退](https://hf-mirror.com/Loskh/CraftZero) 和本地缓存。

宿主实现在线更新时，应验证清单签名、版本和引擎兼容性，再核对权重大小和 SHA-256。下载或校验失败时保留原模型。等当前制作结束且所有推理调用完成后，再切换到新引擎。

### 发布兼容的新权重

每次发布使用新文件名和递增的整数版本。先用目标引擎验证权重，再用 OpenSSL 和发布私钥生成签名清单。私钥默认在发布者本机 `~/.config/craftzero/model-signing.pem`，请独立备份，勿提交或随包分发。更换密钥须同步更新客户端公钥。

```sh
python inference/scripts/sign_model.py /path/to/exit45_soup.safetensors --version 45 --output models/manifest.json
```

在模型仓库同一提交中上传新权重、清单和更新后的模型卡，保留旧文件以便镜像同步期间继续下载。仅兼容现有规则与模型协议的版本可直接更新。新的协议或制作规则需先发布适配的客户端。

## ABI v1

[C 头文件](../inference/include/craftzero.h) 使用默认对齐、C 调用约定、UTF-8 零结尾字符串。C# 封装使用 SafeHandle。调用会阻塞当前线程。每个实例独立持有模型和会话缓存。线程参数默认 1，0 表示使用全部核心。可选目录缓存最大 2048 MB。

- `cz_abi_version()` 返回 1。先用 `cz_create` 创建实例，再调用 `cz_advise`。结构体不经过 JSON。请求和输出在 x64 上分别是 136 和 24 字节。返回的 action 为 -1 时没有动作。
- `cz_advise_json` 可获取候选动作、模型评分和元数据。它复用 [HTTP 请求协议](serve-api.md)，额外要求显式传入正整数 `recipe.rlvl` 和布尔值 `recipe.is_cosmic`。HTTP 同时收到两者时也优先采用调用方提供的身份，旧请求仍自动匹配。
- `cz_lookup_json` 接受例如 `{"recipe_id":37391,"level":100}` 的过滤条件，返回 matches 和 total。需启用 catalog 并在创建时指定文件路径。即便加载了目录，推理仍直接使用传入的配方。
- 创建、查询和推理成功时返回空指针。失败时返回错误字符串。所有返回的错误和 JSON 字符串都由调用方用 `cz_string_free` 释放一次。所有调用结束后用 `cz_destroy` 释放句柄。后台线程池可能继续存活，DLL 应保留到进程退出。
- 使用可信权重和配方快照。调用方负责遵守指针、长度和生命周期约定。进程内推理与宿主共享内存及资源。

## 更新配方快照

构建不访问网络。HTTP 构建由 craftzero-data 的 embedded 特性压缩并嵌入仓库的 `data/raphael_catalog.json`。启用 `catalog` 的动态库可以读取同格式的外部 JSON。更新时可在仓库根目录运行以下命令。需要 Python 3.11 以上，无额外依赖。

```sh
python datagen/src/craftzero/catalog_gen.py --output data/raphael_catalog.next.json
```

生成工具从 XIVAPI v2 获取 Recipe、RecipeLevelTable、GathererCrafterLvAdjustTable 和 WKSMissionUnit。首个响应确定版本和 schema，后续请求固定这两个值。可用 `--version` 指定游戏数据版本。新文件的 source 字段记录来源。核对差异后再替换现有 JSON。此工具只更新推理配方目录，训练材料表需单独维护。

以版本 `a6763f1ad063eb10` 核对，当前快照中的 13,892 条配方、800 条等级记录（含占位行）和 101 条等级调整记录逐项相同。该版本是对照数据的版本，原始快照生成时没有记录上游提交。

## 验证

```sh
cd inference
cargo test --locked -p craftzero-engine -p craftzero-core -p craftzero-data -p craftzero-inference -p craftzero-search -p craftzero-serve --features craftzero-inference/catalog
cargo build --locked --release -p craftzero-inference --features catalog
LD_LIBRARY_PATH="$PWD/target/release" dotnet run --project bindings/Smoke -- /path/to/exit44_soup.safetensors ../data/raphael_catalog.json
```

默认 DLL 的冒烟测试省略第二个参数。Windows 先编译 Smoke，将 DLL 放在 Smoke 程序集旁再运行。若测试时已启动使用相同权重的全新 HTTP 实例，可传入第三个参数 `http://127.0.0.1:8765` 核对首次动作和配方计算结果。
