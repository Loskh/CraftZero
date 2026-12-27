# CraftZero 进程内推理

构建目标为 x64。默认动态库只需模型权重。ACT 版本额外支持读取外部配方快照。两种构建的文件名相同，请分目录保存。原有 Python 用的 `craftzero_solver` 保持独立。

## 构建与安装

在仓库根目录执行。Windows 产物位于 `inference/target/release/craftzero_inference.dll`，Linux 对应 `libcraftzero_inference.so`。

```powershell
# Craftimizer
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference

# ACT（生成同名 DLL）
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features catalog
dotnet build act-extension -c Release -p:ActDir="D:\Games\FFXIV_Utils\ACT"
```

### ACT 与 OverlayPlugin

1. 将 `CraftZeroExtension.dll`、启用 catalog 的 `craftzero_inference.dll`、`exit44_soup.safetensors` 和 `data/raphael_catalog.json` 放在同一目录。使用 64 位 ACT，加载 OverlayPlugin 和 CraftZeroExtension。
2. 在 OverlayPlugin 中加载本地 `overlay/index.html`，保留同目录的 JS 和 CSS。打开设置并勾选「使用 ACT 本地推理（DLL）」。状态应为「DLL: 在线」。旧配置默认继续用 HTTP。
3. 本地模式通过 OverlayPlugin 调用 ACT 扩展。扩展在后台依次处理模型加载、目录查询和推理。无需启动 craftzero-serve。加载失败时可悬停查看错误。收藏品档位与技能图标沿用现有外部数据源，仍可能联网。
4. 求解缓存位于 `%LOCALAPPDATA%\CraftZero\cache\solver`。手动替换 DLL 或快照后请重启 ACT。在线权重更新在下一次制作开始时生效。

### Craftimizer

将 [CraftZero.cs](../inference/bindings/CraftZero.cs)、[ModelUpdates.cs](../inference/bindings/ModelUpdates.cs) 和 [CraftimizerAdapter.cs](../inference/bindings/CraftimizerAdapter.cs) 加入使用 Craftimizer.Simulator 的项目，发布时将默认 DLL 与 [模型权重](https://huggingface.co/Loskh/CraftZero/resolve/main/exit44_soup.safetensors) 放在插件程序集旁。适配器按 [Craftimizer 47241ad](https://github.com/WorkingRobot/Craftimizer/tree/47241ad87fd2bbea133ca9a0ad9ffaaf2a5692f8) 的 Simulator 接口编写。调用方管理插件生命周期与 UI。

```csharp
// 插件初始化时创建一次，卸载时调用 engine.Dispose()。
var models = new CraftZero.ModelUpdates(Path.Combine(pluginDir, "exit44_soup.safetensors"));
var current = models.LocalPath();
if (!File.Exists(current)) current = await models.UpdateAsync();
var engine = new CraftZero.Inference(current);

// 在游戏线程读取 Lumina 和当前盘面，向工作线程传递值类型快照。
var request = CraftZero.CraftimizerAdapter.CreateRequest(
    state, recipeData.RecipeId, recipeData.Table.RowId, isCosmic, craftId, observedAction);
request.Sims = 512;
var advice = await Task.Run(() => engine.Advise(request));
var action = CraftZero.CraftimizerAdapter.ToAction(advice.Action);
```

- 使用等级同步后 `RecipeData.Table.RowId` 作为实际配方等级。传入本次制作唯一的 `ulong craftId` 并按步顺序调用。编辑器预演设 `request.Source = 1`。用真实上一步动作区分观察和中级加工。返回结果前检查当前制作与步数是否仍匹配。
- `isCosmic` 来自宇宙探索任务与配方的关联。稳手为零时仍可能是宇宙探索。当前上游 Simulator 未表示稳手与奇迹之材，适配器默认关闭。宿主若支持这些技能，需额外填充配方初始次数、盘面剩余次数、持续时间与可用状态，处理动作 35 和 37。`ToAction` 遇到未映射技能或终局返回 null。
- `CzRequest.Create()` 默认目标为满品质，未观察到动作。适配器会采用已有收藏品目标。目标 0 表示只完成进展。所有动作编号采用 [CraftZero 动作表](serve-api.md)，与 Craftimizer 枚举顺序不同。

## 在线更新与离线回退

[Hugging Face 模型仓库](https://huggingface.co/Loskh/CraftZero) 公开提供权重和签名清单。客户端先访问 `https://huggingface.co/Loskh/CraftZero/resolve/main/`，请求超时、下载失败、清单验签或权重校验失败时，对相应文件改用 `https://hf-mirror.com/Loskh/CraftZero/resolve/main/`。两个源均匿名访问。模型在本地运行，更新请求不包含制作盘面。

- ACT 首次启用本地推理时优先使用已验证的缓存或随包权重，并在后台检查一次更新。没有任何本地文件时会先尝试下载。已加载的引擎在本次制作期间保持不变。新权重加载成功后才释放旧引擎。
- Craftimizer 可在后台调用 `await models.UpdateAsync()`。成功时得到模型路径。检查失败时捕获异常并继续使用已有引擎。若路径有变化，等当前制作结束、所有推理调用完成后再用新路径创建引擎。纯离线宿主只需使用 `LocalPath()` 或传入自己的本地路径。Rust DLL 和 HTTP 服务本身不会发起网络请求。
- 两个宿主共享 `%LOCALAPPDATA%\CraftZero\models`。成功检查后 12 小时内优先复用，手动检查可传入 `force: true`。文件锁避免两个进程同时写入。更新器校验签名、规则版本、编码器、ABI、文件大小和 SHA-256，拒绝降级以及同版本换包。新权重按哈希命名，先写临时文件再替换，最后才切换清单。旧权重暂不自动删除。

### 发布兼容的新权重

每次发布使用新文件名和递增的整数版本。先用目标引擎验证权重，再用 OpenSSL 和发布私钥生成签名清单。私钥默认在发布者本机 `~/.config/craftzero/model-signing.pem`，请独立备份，勿提交或随包分发。更换密钥须同步更新客户端公钥。

```sh
python inference/scripts/sign_model.py /path/to/exit45_soup.safetensors --version 45 --output models/manifest.json
```

在模型仓库同一提交中上传新权重、清单和更新后的模型卡，保留旧文件以便镜像同步期间继续下载。仅兼容现有规则与模型协议的版本可直接更新。新的协议或制作规则需先发布适配的客户端。测试可在 `inference` 目录执行 `dotnet run --project bindings/Smoke -- --updates /path/to/exit44_soup.safetensors`，使用与本地清单相符的权重即可离线模拟故障。

## ABI v1

[C 头文件](../inference/include/craftzero.h) 使用默认对齐、C 调用约定、UTF-8 零结尾字符串。C# 封装使用 SafeHandle。调用会阻塞当前线程。每个实例独立持有模型和会话缓存。线程参数默认 1，0 表示使用全部核心。可选目录缓存最大 2048 MB。

- `cz_abi_version()` 返回 1。先用 `cz_create` 创建实例，再调用 `cz_advise`。结构体不经过 JSON。请求和输出在 x64 上分别是 136 和 24 字节。返回的 action 为 -1 时没有动作。
- `cz_advise_json` 可获取候选动作、模型评分和元数据。它复用 [HTTP 请求协议](serve-api.md)，额外要求显式传入正整数 `recipe.rlvl` 和布尔值 `recipe.is_cosmic`。HTTP 同时收到两者时也优先采用调用方提供的身份，旧请求仍自动匹配。
- `cz_lookup_json` 接受例如 `{"recipe_id":37391,"level":100}` 的过滤条件，返回 matches 和 total。需启用 catalog 并在创建时指定文件路径。即便加载了目录，推理仍直接使用传入的配方。
- 创建、查询和推理成功时返回空指针。失败时返回错误字符串。所有返回的错误和 JSON 字符串都由调用方用 `cz_string_free` 释放一次。所有调用结束后用 `cz_destroy` 释放句柄。后台线程池可能继续存活，DLL 应保留到进程退出。
- 使用可信权重和配方快照。调用方负责遵守指针、长度和生命周期约定。进程内推理与宿主共享内存及资源。

## 更新配方快照

构建不访问网络。HTTP 构建由 craftzero-data 的 embedded 特性压缩并嵌入仓库的 `data/raphael_catalog.json`。ACT 使用同格式外部 JSON。更新时可在仓库根目录运行以下命令。需要 Python 3.11 以上，无额外依赖。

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
