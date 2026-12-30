# 复现 `v2r_xp04_nj025_750`

[English](reproduce-en.md) · [评测协议](evaluation.md) · [训练配置](../configs/v2r_xp04_nj025_750.yaml) · [训练记录](v2r_xp04_nj025_750/lineage.json)

有两条路径：路径 A 用发布包中的权重做评测和部署，路径 B 从随机参数训练。所有命令在仓库根目录执行。

## 环境

- Rust 1.85 或更新（edition 2024）。
- Python 3.11 或更新，以及 [uv](https://docs.astral.sh/uv/)。先执行 `uv sync`。
- 训练需要 CUDA 或 ROCm GPU。`uv.lock` 固定的是 CPU 版 PyTorch，请在虚拟环境中另装匹配的 GPU 版（2.5 或更新），之后一律用 `uv run --no-sync`，避免被换回 CPU 版。
- Windows 可执行文件带 `.exe` 后缀，传给脚本的路径也要带上。环境动态库在 Windows 上是 `craftzero_env.dll`，Linux 上是 `libcraftzero_env.so`。多行命令用 bash 的 `\` 续行，PowerShell 中换成反引号。

## 路径 A：用发布包评测和部署

### 1. 校验权重

把发布包中的 `v2r_xp04_nj025_750.safetensors` 放到任意目录，下文记作 `<model>`。

```powershell
(Get-FileHash <model> -Algorithm SHA256).Hash.ToLower()   # Linux: sha256sum <model>
```

结果必须等于 [lineage.json](v2r_xp04_nj025_750/lineage.json) 中的 `model.safetensors_sha256`：

```text
85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d
```

### 2. 构建核心库

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

用 `{"model": "<model>"}` 调用 `cz_create_json`（C# 为 `Inference.FromOptionsJson`）。该构建默认开启 `table_free`，`cz_info_json` 应报告 `"table_free": true`。

### 3. 四面板配对评测

先编译 FFI（场景生成需要）和带无表预设的评测程序。评测程序放在单独目录，避免覆盖默认构建。

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-ffi
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-bench --features v8-tablefree-default --target-dir inference/target-tf
uv run --no-sync craftzero scenarios --dataset v2 --out runs/coverage-v2/cases
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model> --bench inference/target-tf/release/craftzero-bench --scenarios runs/coverage-v2/cases --out runs/accept/v2r_xp04_nj025_750
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model> --bench inference/target-tf/release/craftzero-bench --scenarios runs/coverage-v2/cases --out runs/accept/v2r_xp04_nj025_750 --verify
uv run --no-sync python scripts/compare_paired_runs.py --runs runs/accept/v2r_xp04_nj025_750 --labels v2r_xp04_nj025_750 --scenarios runs/coverage-v2/cases --out runs/accept/report
```

评测可断点续跑，重复同一条命令即可。`--verify` 只读核对，缺任何分片都会失败。要和参照模型比较时，用参照模型和它自己的评测程序另跑一个目录，再把两个目录一起传给 `compare_paired_runs.py`，候选放在最后：`--runs runs/accept/reference runs/accept/v2r_xp04_nj025_750 --labels reference v2r_xp04_nj025_750`。判定标准见[评测协议](evaluation.md)。

## 路径 B：从零训练

> **硬件确定性边界。** 换 GPU、驱动或 PyTorch 版本后，权重不会逐位相同，`lineage.json` 中的权重 SHA-256 只用于核对发布文件。自行训练出的模型须通过独立的四面板验收。

注意事项：

- `learn-policy` 和 `policy_opening.py` 要求 `--out` 目录不存在。
- 续训时父检查点旁必须保留它的 `manifest.json`，不要单独挪动 `.pt` 文件。
- 网络结构在 Stage 1a 确定。带 `--init` 的阶段沿用父模型的 512×4 / 256。
- `learn-policy` 默认加载 `inference/target/release/` 下的 `craftzero_env` 动态库，可用 `--env-lib` 指定。`exit_collect_v2.py screen` 必须显式传 `--env-lib`。
- 不要用 `python -O` 运行采数脚本，严格回放依赖断言。

### Stage 0：编译与生成场景

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-ffi -p craftzero-bench
uv run --no-sync craftzero scenarios --dataset v2 --out runs/coverage-v2/cases
```

`runs/coverage-v2/cases/manifest.json` 的 `freeze` 字段应为 `ec30f6dbb033b7b42ed842cb56f04bfbf0ec8fc67c13fb56512129f2e00927a0`。

### Stage 1a–1e：PPO

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --out runs/v2b-512x4-s1 \
  --width 512 --blocks 4 --value-hidden 256 \
  --device cuda --precision fp32 --seed 20270321 \
  --envs 4096 --horizon 32 --batch 8192 --epochs 3 \
  --updates 1280 --anneal 1280 --save-every 160 \
  --lr 0.00038 --max-lr 0.0008 --min-lr 4e-05 --kl 0.012 --clip 0.2 \
  --entropy 0.016 --end-entropy 0.004 --gae 0.95 \
  --difficulty 0.15 --ramp 500 --synthetic 0.75 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0015 --bust-penalty 0.0 --miss-penalty 0.0 --win-bce-weight 0.6 \
  --eval-seeds 16 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s1/policy-001280.pt \
  --out runs/v2b-512x4-s2 \
  --device cuda --precision bf16 --seed 20270322 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2400 --anneal 2400 --save-every 200 \
  --lr 0.00016 --max-lr 0.00028 --min-lr 2.5e-05 --kl 0.0045 --clip 0.2 \
  --entropy 0.004 --end-entropy 0.001 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0035 --bust-penalty 0.25 --miss-penalty 0.6 --win-bce-weight 0.6 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s2/policy-002400.pt \
  --out runs/v2b-512x4-s3 \
  --device cuda --precision bf16 --seed 20270323 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2800 --anneal 2800 --save-every 200 \
  --lr 7e-05 --max-lr 0.00012 --min-lr 1.5e-05 --kl 0.002 --clip 0.2 \
  --entropy 0.0014 --end-entropy 0.0004 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0028 --bust-penalty 0.15 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s3/policy-002800.pt \
  --out runs/v2b-512x4-s4 \
  --device cuda --precision bf16 --seed 20270324 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2800 --anneal 2800 --save-every 200 \
  --lr 5.5e-05 --max-lr 9.5e-05 --min-lr 1e-05 --kl 0.002 --clip 0.2 \
  --entropy 0.001 --end-entropy 0.00025 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.7 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0025 --bust-penalty 0.2 --miss-penalty 1.15 --win-bce-weight 0.6 \
  --condition-dropout 0.3 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s4/policy-002800.pt \
  --out runs/v2b-512x4-s5 \
  --device cuda --precision bf16 --seed 20270325 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2400 --anneal 2400 --save-every 200 \
  --lr 4e-05 --max-lr 6e-05 --min-lr 8e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0009 --end-entropy 0.0002 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 \
  --eval-seeds 24 --eval-base 400000
```

Stage 1e 跑满 2,400 次更新，后续使用第 1,200 次的存档 `runs/v2b-512x4-s5/policy-001200.pt`。

### Stage 1f：神速技巧开局

```bash
uv run --no-sync python scripts/policy_opening.py \
  --scenarios runs/coverage-v2/cases --init runs/v2b-512x4-s5/policy-001200.pt --out runs/v2b-512x4-h5 --max-steps 128 \
  --seed 20270103 --synthetic 2048 --base 710000 --seeds 16 --chunk 4 --steps 600 --lr 0.04 --risk-weight 25.0
uv run --no-sync craftzero export-policy --model runs/v2b-512x4-h5/policy.pt --out runs/v2b-512x4-h5/policy.safetensors
```

`runs/v2b-512x4-h5/manifest.json` 中的 `cases` 应为 `2b07913a415bfe347c0a6edf66046e34b07a551803246becfad48d3a5441f2f8`。

### Stage 2：采集并编译 xp02

采数分三步：`screen` 在 Train 上挑选题目，`collect` 做配对搜索对局并逐步回放校验，`report` 汇总。xp02 分两批，起始种子分别是 3100000 和 3500000，第二批用 `--exclude-selection` 排除第一批。

> **记录缺口。** `lineage.json` 没有记录两批的 `screen` 参数。已知编译结果是 575 题、13,800 个配对、115 个配方组。请用 `--per-group`、`--max-cases` 控制两批题数合计为 575。选题不同，数据集 SHA-256 也会不同。

```bash
uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --env-lib inference/target/release/craftzero_env.dll --out runs/xp02-v2b/screen1
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp02-v2b/screen1/selection.json --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --bench inference/target/release/craftzero-bench --out runs/xp02-v2b/batch1 --games 24 --sims 512 --nodes 25000 --base 3100000

uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --env-lib inference/target/release/craftzero_env.dll --exclude-selection runs/xp02-v2b/screen1/selection.json --out runs/xp02-v2b/screen2
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp02-v2b/screen2/selection.json --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --bench inference/target/release/craftzero-bench --out runs/xp02-v2b/batch2 --games 24 --sims 512 --nodes 25000 --base 3500000

uv run --no-sync python scripts/exit_train_v2.py compile --folders runs/xp02-v2b/batch1 runs/xp02-v2b/batch2 --out runs/xp02-v2b/xp02_575.npz
```

可用 `--shard i --num-shards N` 并行采集。**所有分片结束后，必须再执行一次不带这两个参数的 `collect`**，它校验全部分片并写出 `replay-<题数>.json`。之后可运行报告：

```bash
uv run --no-sync python scripts/exit_collect_v2.py report --folder runs/xp02-v2b/batch1 --selection runs/xp02-v2b/screen1/selection.json --count <题数>
```

### Stage 3：带搜索蒸馏的 PPO（`v2h_ppg_750`）

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-h5/policy.pt \
  --out runs/v2h-ppg-clean/v2h_ppg_v2b \
  --device cuda --precision bf16 --seed 20270901 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 1000 --anneal 1000 --save-every 250 \
  --lr 2.5e-05 --max-lr 4e-05 --min-lr 6e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0005 --end-entropy 0.00015 --gae 0.96 \
  --difficulty 1.0 --ramp 1 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 \
  --eval-seeds 8 --eval-base 400000 \
  --exit-dataset runs/xp02-v2b/xp02_575.npz \
  --exit-pi-weight 0.06 --exit-val-weight 0.0 --exit-batch 1024 --exit-steps 16 \
  --exit-rescued-weight 3.0 --exit-anchor-kl 0.35
```

第 750 次更新的存档 `runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt` 即 `v2h_ppg_750`。导出供 Stage 4 使用：

```bash
uv run --no-sync craftzero export-policy --model runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt --out runs/v2h-ppg-clean/v2h_ppg_750.safetensors
```

### Stage 4：采集并编译 xp04

用 `v2h_ppg_750` 重新选题和采数。`--tuning` 必须与下面的 JSON 一致，并加 `--record-top-actions`。xp04 的 `screen` 参数同样没有记录，编译结果是 575 题、13,800 个配对、82 个配方组。

```bash
uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2h-ppg-clean/v2h_ppg_750.safetensors --env-lib inference/target/release/craftzero_env.dll --out runs/xp04-v6/screen
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp04-v6/screen/selection.json --scenarios runs/coverage-v2/cases --model runs/v2h-ppg-clean/v2h_ppg_750.safetensors --bench inference/target/release/craftzero-bench --out runs/xp04-v6/batch1 --games 24 --sims 512 --nodes 25000 --base 3300000 --record-top-actions \
  --tuning '{"co_root_passthrough": true, "handoff_probe_nodes": 25000, "handoff_reactive_excellent": true, "horizon_prior_min": 0.3, "horizon_scale": 4.0}'
uv run --no-sync python scripts/exit_train_v2.py compile --folders runs/xp04-v6/batch1 --out runs/xp04-v6/xp04_575.npz
```

Windows PowerShell 5.1 会丢掉传给原生程序的双引号，需把 JSON 中的 `"` 写成 `\"`。

### Stage 5：`v2r_xp04_nj025_750`

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt \
  --out runs/v2r-xp04-nj025 \
  --device cuda --precision bf16 --seed 20271241 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 750 --anneal 750 --save-every 250 \
  --lr 2.5e-05 --max-lr 4e-05 --min-lr 6e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0005 --end-entropy 0.00015 --gae 0.96 \
  --difficulty 1.0 --ramp 1 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 --normal-jitter 0.25 \
  --eval-seeds 8 --eval-base 400000 \
  --exit-dataset runs/xp04-v6/xp04_575.npz \
  --exit-pi-weight 0.06 --exit-val-weight 0.0 --exit-batch 1024 --exit-steps 16 \
  --exit-rescued-weight 3.0 --exit-anchor-kl 0.35 --exit-target-temp 1.0
```

```bash
uv run --no-sync craftzero export-policy --model runs/v2r-xp04-nj025/policy-000750.pt --out runs/v2r-xp04-nj025/v2r_xp04_nj025_750.safetensors
```

### Stage 6：构建与验收

按路径 A 的第 2、3 步，用确切的 `--features` 构建服务和评测程序，以 `runs/v2r-xp04-nj025/v2r_xp04_nj025_750.safetensors` 作为 `<model>` 运行四面板配对评测。
