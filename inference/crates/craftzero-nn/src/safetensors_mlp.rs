use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use gemm::Parallelism;
use safetensors::SafeTensors;
use serde::Serialize;
use sha2::{Digest, Sha256};

use craftzero_core::{FEATURE_DIM, NUM_ACTIONS};

use crate::{
    BatchOutput, ModelInfo, NeuralBackend,
    policy::{POLICY_DIM, POLICY_SCHEMA, POLICY_SCHEMA_V2},
};

const LN_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    /// Row-major weights stored as `[in_dim, out_dim]` (pre-transposed from PyTorch `[out_dim, in_dim]`)
    /// so `y[b, o] = sum_k x[b, k] * w[k, o]` maps cleanly to a single `gemm::gemm` call.
    weight_t: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearLayer {
    fn from_tensors(st: &SafeTensors<'_>, prefix: &str) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let w_view = st
            .tensor(&w_name)
            .with_context(|| format!("missing tensor '{w_name}'"))?;
        let b_view = st
            .tensor(&b_name)
            .with_context(|| format!("missing tensor '{b_name}'"))?;
        if w_view.dtype() != safetensors::Dtype::F32 || b_view.dtype() != safetensors::Dtype::F32 {
            bail!("expected F32 tensors for layer '{prefix}'");
        }
        let w_shape = w_view.shape();
        if w_shape.len() != 2 {
            bail!("expected 2D weight for '{w_name}', got {w_shape:?}");
        }
        let out_dim = w_shape[0];
        let in_dim = w_shape[1];
        let w_raw = bytes_to_f32_vec(w_view.data())?;
        let bias = bytes_to_f32_vec(b_view.data())?;
        if bias.len() != out_dim {
            bail!(
                "bias len mismatch for '{b_name}': {} != {out_dim}",
                bias.len()
            );
        }
        // Transpose [out_dim, in_dim] -> [in_dim, out_dim]
        let mut weight_t = vec![0.0_f32; in_dim * out_dim];
        for o in 0..out_dim {
            let src_row = &w_raw[o * in_dim..(o + 1) * in_dim];
            for k in 0..in_dim {
                weight_t[k * out_dim + o] = src_row[k];
            }
        }
        Ok(Self {
            in_dim,
            out_dim,
            weight_t,
            bias,
        })
    }

    #[inline]
    fn forward(&self, input: &[f32], batch_size: usize, output: &mut [f32]) {
        debug_assert_eq!(input.len(), batch_size * self.in_dim);
        debug_assert_eq!(output.len(), batch_size * self.out_dim);
        // C[B, O] = A[B, K] * B[K, O]
        // In gemm column/row strides: row-major matrix with rows=M, cols=N has rs=N, cs=1.
        let m = batch_size;
        let k = self.in_dim;
        let n = self.out_dim;
        if m == 1 {
            // Clean iterator-zipped GEMV so LLVM auto-vectorizes with AVX2/AVX-512 FMA.
            let x = &input[..k];
            let y = &mut output[..n];
            y.copy_from_slice(&self.bias);
            for (kk, &xk) in x.iter().enumerate() {
                if xk == 0.0 {
                    continue;
                }
                let row = &self.weight_t[kk * n..(kk + 1) * n];
                for (yi, &wi) in y.iter_mut().zip(row.iter()) {
                    *yi = xk.mul_add(wi, *yi);
                }
            }
            return;
        }
        let par = if m >= 64 {
            Parallelism::Rayon(0)
        } else {
            Parallelism::None
        };
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                output.as_mut_ptr(),
                1,          // dst_cs (col stride)
                n as isize, // dst_rs (row stride)
                false,      // read_dst
                input.as_ptr(),
                1,          // lhs_cs
                k as isize, // lhs_rs
                self.weight_t.as_ptr(),
                1,          // rhs_cs
                n as isize, // rhs_rs
                0.0_f32,
                1.0_f32,
                false,
                false,
                false,
                par,
            );
        }
        for b in 0..m {
            let row = &mut output[b * n..(b + 1) * n];
            for (yi, &bi) in row.iter_mut().zip(self.bias.iter()) {
                *yi += bi;
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn from_tensors(st: &SafeTensors<'_>, prefix: &str) -> Result<Self> {
        let w_view = st
            .tensor(&format!("{prefix}.weight"))
            .with_context(|| format!("missing '{prefix}.weight'"))?;
        let b_view = st
            .tensor(&format!("{prefix}.bias"))
            .with_context(|| format!("missing '{prefix}.bias'"))?;
        let weight = bytes_to_f32_vec(w_view.data())?;
        let bias = bytes_to_f32_vec(b_view.data())?;
        if weight.len() != bias.len() {
            bail!("LayerNorm shape mismatch for '{prefix}'");
        }
        Ok(Self {
            dim: weight.len(),
            weight,
            bias,
        })
    }

    #[inline]
    fn forward_inplace(&self, buf: &mut [f32], batch_size: usize) {
        let d = self.dim;
        let inv_d = 1.0_f32 / d as f32;
        for b in 0..batch_size {
            let row = &mut buf[b * d..(b + 1) * d];
            let mut sum = 0.0_f32;
            for &v in row.iter() {
                sum += v;
            }
            let mean = sum * inv_d;
            let mut var_sum = 0.0_f32;
            for &v in row.iter() {
                let diff = v - mean;
                var_sum += diff * diff;
            }
            let inv_std = 1.0_f32 / (var_sum * inv_d + LN_EPS).sqrt();
            for i in 0..d {
                row[i] = (row[i] - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }

    #[inline]
    fn forward_copy(&self, src: &[f32], dst: &mut [f32], batch_size: usize) {
        dst.copy_from_slice(src);
        self.forward_inplace(dst, batch_size);
    }
}

#[derive(Debug, Clone)]
struct ResMLPBlock {
    norm: LayerNorm,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

impl ResMLPBlock {
    fn from_tensors(st: &SafeTensors<'_>, idx: usize) -> Result<Self> {
        let p = format!("blocks.{idx}");
        Ok(Self {
            norm: LayerNorm::from_tensors(st, &format!("{p}.norm"))?,
            fc1: LinearLayer::from_tensors(st, &format!("{p}.fc1"))?,
            fc2: LinearLayer::from_tensors(st, &format!("{p}.fc2"))?,
        })
    }
}

#[inline]
fn silu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        let x = *v;
        *v = x / (1.0_f32 + (-x).exp());
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0_f32 / (1.0_f32 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0_f32 + e)
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("tensor byte length {} is not a multiple of 4", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

#[derive(Default)]
struct ScratchBuffers {
    h: Vec<f32>,
    tmp1: Vec<f32>,
    tmp2: Vec<f32>,
    head_mid: Vec<f32>,
    val_out: Vec<f32>,
    aux_out: Vec<f32>,
    rem_out: Vec<f32>,
}

impl ScratchBuffers {
    fn ensure(&mut self, batch_size: usize, d: usize, d_half: usize) {
        let bd = batch_size * d;
        let bh = batch_size * d_half;
        if self.h.len() != bd {
            self.h.resize(bd, 0.0);
        }
        if self.tmp1.len() != bd {
            self.tmp1.resize(bd, 0.0);
        }
        if self.tmp2.len() != bd {
            self.tmp2.resize(bd, 0.0);
        }
        if self.head_mid.len() != bh {
            self.head_mid.resize(bh, 0.0);
        }
        if self.val_out.len() != batch_size {
            self.val_out.resize(batch_size, 0.0);
        }
        if self.aux_out.len() != batch_size * 2 {
            self.aux_out.resize(batch_size * 2, 0.0);
        }
        if self.rem_out.len() != batch_size {
            self.rem_out.resize(batch_size, 0.0);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<ScratchBuffers> = RefCell::new(ScratchBuffers::default());
}

/// Rust SIMD backend. Weights determine the encoder and output schema.
pub struct SafetensorsMlp(Box<dyn NeuralBackend>);

impl NeuralBackend for SafetensorsMlp {
    fn model_info(&self) -> &ModelInfo {
        self.0.model_info()
    }
    fn forward_batch(&self, features: &[f32], batch_size: usize) -> BatchOutput {
        self.0.forward_batch(features, batch_size)
    }
}

struct ClassicMlp {
    info: ModelInfo,
    hidden_dim: usize,
    input_fc: LinearLayer,
    input_norm: LayerNorm,
    blocks: Vec<ResMLPBlock>,
    final_norm: LayerNorm,
    policy_fc0: LinearLayer,
    policy_fc2: LinearLayer,
    value_fc0: LinearLayer,
    value_fc2: LinearLayer,
    aux_fc0: LinearLayer,
    aux_fc2: LinearLayer,
    rem_fc0: LinearLayer,
    rem_fc2: LinearLayer,
    max_rem_clamp: f32,
}

impl SafetensorsMlp {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref)
            .with_context(|| format!("failed to read model weights '{}'", path_ref.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let file_sha256 = format!("{:x}", hasher.finalize());

        // Parse safetensors header metadata manually for __metadata__
        if bytes.len() < 8 {
            bail!("safetensors file too short");
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if header_len > bytes.len() - 8 {
            bail!("safetensors header length exceeds file size");
        }
        let header_json: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len])
            .context("invalid safetensors header JSON")?;
        let meta = header_json
            .get("__metadata__")
            .and_then(serde_json::Value::as_object);
        let get_meta = |k: &str, def: &str| -> String {
            meta.and_then(|m| m.get(k))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(def)
                .to_string()
        };

        let schema = get_meta("schema", "");
        let encoder = get_meta("encoder", "");
        let input_dim: usize = get_meta("input_dim", "0").parse().unwrap_or(0);
        let hidden_dim: usize = get_meta("hidden_dim", "0").parse().unwrap_or(0);
        let num_blocks: usize = get_meta("num_blocks", "0").parse().unwrap_or(0);
        let num_actions: usize = get_meta("num_actions", "0").parse().unwrap_or(0);
        let step_penalty: f64 = get_meta("step_penalty", "0.001").parse().unwrap_or(0.001);
        let max_rem_scale: f64 = get_meta("max_remaining_steps_scale", "60.0")
            .parse()
            .unwrap_or(60.0);
        let model_name = get_meta("model_name", "exit44_soup");
        let rules_version = get_meta("rules_version", "");

        if schema == POLICY_SCHEMA {
            if encoder != "policy128"
                || input_dim != POLICY_DIM
                || num_actions != NUM_ACTIONS
                || !(1..=4096).contains(&hidden_dim)
                || num_blocks > 64
                || rules_version != craftzero_core::RULES_VERSION
                || step_penalty != 0.001
                || max_rem_scale != 40.0
            {
                bail!("incompatible policy dimensions, rules or value scaling");
            }
            let info = ModelInfo {
                model_name,
                schema,
                encoder,
                input_dim,
                hidden_dim,
                num_blocks,
                num_actions,
                step_penalty,
                max_remaining_steps_scale: max_rem_scale,
                rules_version,
                sha256: file_sha256,
                source_path: path_ref.to_string_lossy().into_owned(),
                backend: "safetensors-rust-gemm".to_string(),
            };
            let tensors = SafeTensors::deserialize(&bytes)?;
            return Ok(Self(Box::new(PolicyMlp::load(info, &tensors)?)));
        }
        if schema == POLICY_SCHEMA_V2 {
            let value_hidden: usize = get_meta("value_hidden", "0").parse().unwrap_or(0);
            if encoder != "policy128_v2"
                || input_dim != POLICY_DIM
                || num_actions != NUM_ACTIONS
                || !(1..=4096).contains(&hidden_dim)
                || !(1..=2048).contains(&value_hidden)
                || num_blocks > 64
                || rules_version != craftzero_core::RULES_VERSION
                || step_penalty != 0.001
                || max_rem_scale != 40.0
            {
                bail!("incompatible policy-v2 dimensions, rules or value scaling");
            }
            let info = ModelInfo {
                model_name,
                schema,
                encoder,
                input_dim,
                hidden_dim,
                num_blocks,
                num_actions,
                step_penalty,
                max_remaining_steps_scale: max_rem_scale,
                rules_version,
                sha256: file_sha256,
                source_path: path_ref.to_string_lossy().into_owned(),
                backend: "safetensors-rust-gemm".to_string(),
            };
            let tensors = SafeTensors::deserialize(&bytes)?;
            return Ok(Self(Box::new(PolicyV2Mlp::load(
                info,
                value_hidden,
                &tensors,
            )?)));
        }
        if schema != "cz-v4.1"
            || encoder != "C"
            || input_dim != FEATURE_DIM
            || num_actions != NUM_ACTIONS
            || hidden_dim == 0
            || num_blocks == 0
        {
            bail!(
                "unsupported model metadata: schema={schema:?}, encoder={encoder:?}, \
                 input_dim={input_dim}, hidden_dim={hidden_dim}, num_blocks={num_blocks}, \
                 num_actions={num_actions}"
            );
        }

        let st = SafeTensors::deserialize(&bytes)
            .context("failed to deserialize safetensors weights")?;

        let input_fc = LinearLayer::from_tensors(&st, "input_proj.0")?;
        let input_norm = LayerNorm::from_tensors(&st, "input_proj.1")?;
        let mut blocks = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            blocks.push(ResMLPBlock::from_tensors(&st, i)?);
        }
        let final_norm = LayerNorm::from_tensors(&st, "final_norm")?;
        let policy_fc0 = LinearLayer::from_tensors(&st, "policy_head.0")?;
        let policy_fc2 = LinearLayer::from_tensors(&st, "policy_head.2")?;
        let value_fc0 = LinearLayer::from_tensors(&st, "value_head.0")?;
        let value_fc2 = LinearLayer::from_tensors(&st, "value_head.2")?;
        let aux_fc0 = LinearLayer::from_tensors(&st, "aux_head.0")?;
        let aux_fc2 = LinearLayer::from_tensors(&st, "aux_head.2")?;
        let rem_fc0 = LinearLayer::from_tensors(&st, "rem_steps_head.0")?;
        let rem_fc2 = LinearLayer::from_tensors(&st, "rem_steps_head.2")?;

        let info = ModelInfo {
            model_name,
            schema,
            encoder,
            input_dim,
            hidden_dim,
            num_blocks,
            num_actions,
            step_penalty,
            max_remaining_steps_scale: max_rem_scale,
            rules_version,
            sha256: file_sha256,
            source_path: path_ref.to_string_lossy().into_owned(),
            backend: "safetensors-rust-gemm".to_string(),
        };

        Ok(Self(Box::new(ClassicMlp {
            info,
            hidden_dim,
            input_fc,
            input_norm,
            blocks,
            final_norm,
            policy_fc0,
            policy_fc2,
            value_fc0,
            value_fc2,
            aux_fc0,
            aux_fc2,
            rem_fc0,
            rem_fc2,
            max_rem_clamp: (max_rem_scale * 2.0) as f32,
        })))
    }
}

impl NeuralBackend for ClassicMlp {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn forward_batch(&self, features: &[f32], batch_size: usize) -> BatchOutput {
        if batch_size == 0 {
            return BatchOutput {
                policy_logits: Vec::new(),
                p_success: Vec::new(),
                rem_steps: Vec::new(),
                expected_quality_ratio: Vec::new(),
            };
        }
        assert_eq!(features.len(), batch_size * FEATURE_DIM);
        let d = self.hidden_dim;
        let d_half = d / 2;

        let mut policy_logits = vec![0.0_f32; batch_size * NUM_ACTIONS];
        let mut p_success = vec![0.0_f32; batch_size];
        let mut rem_steps = vec![0.0_f32; batch_size];
        let mut expected_quality_ratio = vec![0.0_f32; batch_size];

        SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            sc.ensure(batch_size, d, d_half);
            let bd = batch_size * d;
            let bh = batch_size * d_half;

            // Input projection: Linear -> LayerNorm -> SiLU
            self.input_fc.forward(features, batch_size, &mut sc.h[..bd]);
            self.input_norm.forward_inplace(&mut sc.h[..bd], batch_size);
            silu_inplace(&mut sc.h[..bd]);

            // Residual blocks: x + fc2(silu(fc1(norm(x))))
            for blk in &self.blocks {
                blk.norm
                    .forward_copy(&sc.h[..bd], &mut sc.tmp1[..bd], batch_size);
                blk.fc1
                    .forward(&sc.tmp1[..bd], batch_size, &mut sc.tmp2[..bd]);
                silu_inplace(&mut sc.tmp2[..bd]);
                blk.fc2
                    .forward(&sc.tmp2[..bd], batch_size, &mut sc.tmp1[..bd]);
                for i in 0..bd {
                    sc.h[i] += sc.tmp1[i];
                }
            }

            // Final norm
            self.final_norm.forward_inplace(&mut sc.h[..bd], batch_size);

            // Policy head
            self.policy_fc0
                .forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.policy_fc2
                .forward(&sc.head_mid[..bh], batch_size, &mut policy_logits);

            // Value head -> p_success = sigmoid(logit)
            self.value_fc0
                .forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.value_fc2.forward(
                &sc.head_mid[..bh],
                batch_size,
                &mut sc.val_out[..batch_size],
            );
            for i in 0..batch_size {
                p_success[i] = sigmoid(sc.val_out[i]).clamp(0.0, 1.0);
            }

            // Aux head -> expected_quality_ratio = sigmoid(aux[:, 1])
            self.aux_fc0
                .forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.aux_fc2.forward(
                &sc.head_mid[..bh],
                batch_size,
                &mut sc.aux_out[..batch_size * 2],
            );
            for i in 0..batch_size {
                expected_quality_ratio[i] = sigmoid(sc.aux_out[i * 2 + 1]).clamp(0.0, 1.0);
            }

            // Rem steps head -> softplus(raw).clamp(0.0, 2 * max_rem_scale)
            self.rem_fc0
                .forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.rem_fc2.forward(
                &sc.head_mid[..bh],
                batch_size,
                &mut sc.rem_out[..batch_size],
            );
            for i in 0..batch_size {
                rem_steps[i] = softplus(sc.rem_out[i]).clamp(0.0, self.max_rem_clamp);
            }
        });

        BatchOutput {
            policy_logits,
            p_success,
            rem_steps,
            expected_quality_ratio,
        }
    }
}

struct PolicyMlp {
    info: ModelInfo,
    projection: LinearLayer,
    blocks: Vec<ResMLPBlock>,
    norm: LayerNorm,
    head: LinearLayer,
}

impl PolicyMlp {
    fn load(info: ModelInfo, tensors: &SafeTensors<'_>) -> Result<Self> {
        let d = info.hidden_dim;
        let linear = |prefix: &str, input: usize, output: usize| -> Result<LinearLayer> {
            let layer = LinearLayer::from_tensors(tensors, prefix)?;
            if layer.in_dim != input
                || layer.out_dim != output
                || !layer
                    .weight_t
                    .iter()
                    .chain(&layer.bias)
                    .all(|x| x.is_finite())
            {
                bail!("invalid layer {prefix}");
            }
            Ok(layer)
        };
        let norm = |prefix: &str| -> Result<LayerNorm> {
            let layer = LayerNorm::from_tensors(tensors, prefix)?;
            if layer.dim != d
                || !layer
                    .weight
                    .iter()
                    .chain(&layer.bias)
                    .all(|x| x.is_finite())
            {
                bail!("invalid normalization {prefix}");
            }
            Ok(layer)
        };
        let mut blocks = Vec::with_capacity(info.num_blocks);
        for i in 0..info.num_blocks {
            blocks.push(ResMLPBlock {
                norm: norm(&format!("blocks.{i}.fc.0"))?,
                fc1: linear(&format!("blocks.{i}.fc.1"), d, d)?,
                fc2: linear(&format!("blocks.{i}.fc.3"), d, d)?,
            });
        }
        Ok(Self {
            info,
            projection: linear("proj", POLICY_DIM, d)?,
            blocks,
            norm: norm("head.0")?,
            head: linear("head.2", d, 48)?,
        })
    }
}

impl NeuralBackend for PolicyMlp {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn forward_batch(&self, features: &[f32], n: usize) -> BatchOutput {
        assert_eq!(features.len(), n * POLICY_DIM);
        let d = self.info.hidden_dim;
        let mut result = BatchOutput {
            policy_logits: Vec::with_capacity(n * NUM_ACTIONS),
            p_success: Vec::with_capacity(n),
            rem_steps: Vec::with_capacity(n),
            expected_quality_ratio: Vec::with_capacity(n),
        };
        if n == 0 {
            return result;
        }
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let sc = &mut *sc;
            sc.ensure(n, d, 48);
            self.projection.forward(features, n, &mut sc.h);
            for block in &self.blocks {
                block.norm.forward_copy(&sc.h, &mut sc.tmp1, n);
                block.fc1.forward(&sc.tmp1, n, &mut sc.tmp2);
                silu_inplace(&mut sc.tmp2);
                block.fc2.forward(&sc.tmp2, n, &mut sc.tmp1);
                for (x, y) in sc.h.iter_mut().zip(&sc.tmp1) {
                    *x += y;
                }
            }
            self.norm.forward_inplace(&mut sc.h, n);
            silu_inplace(&mut sc.h);
            self.head.forward(&sc.h, n, &mut sc.head_mid);
            for row in sc.head_mid.chunks_exact(48) {
                result.policy_logits.extend_from_slice(&row[..NUM_ACTIONS]);
                // The shaped PPO return at index 38 is only used by the learner.
                result.p_success.push(sigmoid(row[NUM_ACTIONS + 1]));
                result
                    .expected_quality_ratio
                    .push(row[NUM_ACTIONS + 2].clamp(0., 1.));
                result
                    .rem_steps
                    .push((40. * row[NUM_ACTIONS + 3]).clamp(0., 80.));
            }
        });
        result
    }
}

struct PolicyV2Mlp {
    info: ModelInfo,
    value_hidden: usize,
    projection: LinearLayer,
    blocks: Vec<ResMLPBlock>,
    p_norm: LayerNorm,
    p_head: LinearLayer,
    v_norm: LayerNorm,
    v_fc1: LinearLayer,
    v_fc2: LinearLayer,
}

impl PolicyV2Mlp {
    fn load(info: ModelInfo, value_hidden: usize, tensors: &SafeTensors<'_>) -> Result<Self> {
        let d = info.hidden_dim;
        // Every layer read below is recorded so leftover tensors can be rejected.
        let consumed = RefCell::new(HashSet::new());
        let consume = |prefix: &str| {
            let mut names = consumed.borrow_mut();
            names.insert(format!("{prefix}.weight"));
            names.insert(format!("{prefix}.bias"));
        };
        let linear = |prefix: &str, input: usize, output: usize| -> Result<LinearLayer> {
            consume(prefix);
            let layer = LinearLayer::from_tensors(tensors, prefix)?;
            if layer.in_dim != input
                || layer.out_dim != output
                || !layer
                    .weight_t
                    .iter()
                    .chain(&layer.bias)
                    .all(|x| x.is_finite())
            {
                bail!("invalid layer {prefix}");
            }
            Ok(layer)
        };
        let norm = |prefix: &str| -> Result<LayerNorm> {
            consume(prefix);
            let layer = LayerNorm::from_tensors(tensors, prefix)?;
            if layer.dim != d
                || !layer
                    .weight
                    .iter()
                    .chain(&layer.bias)
                    .all(|x| x.is_finite())
            {
                bail!("invalid normalization {prefix}");
            }
            Ok(layer)
        };
        let mut blocks = Vec::with_capacity(info.num_blocks);
        for i in 0..info.num_blocks {
            blocks.push(ResMLPBlock {
                norm: norm(&format!("blocks.{i}.fc.0"))?,
                fc1: linear(&format!("blocks.{i}.fc.1"), d, d)?,
                fc2: linear(&format!("blocks.{i}.fc.3"), d, d)?,
            });
        }
        let model = Self {
            info,
            value_hidden,
            projection: linear("proj", POLICY_DIM, d)?,
            blocks,
            p_norm: norm("p_head.0")?,
            p_head: linear("p_head.2", d, NUM_ACTIONS)?,
            v_norm: norm("v_norm")?,
            v_fc1: linear("v_mlp.0", d + POLICY_DIM, value_hidden)?,
            v_fc2: linear("v_mlp.2", value_hidden, 4)?,
        };
        let consumed = consumed.borrow();
        let mut unexpected: Vec<&str> = tensors
            .names()
            .into_iter()
            .map(String::as_str)
            .filter(|name| !consumed.contains(*name))
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            bail!("unexpected tensors in policy-v2 weights: {unexpected:?}");
        }
        Ok(model)
    }
}

impl NeuralBackend for PolicyV2Mlp {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn forward_batch(&self, features: &[f32], n: usize) -> BatchOutput {
        assert_eq!(features.len(), n * POLICY_DIM);
        let d = self.info.hidden_dim;
        let vh = self.value_hidden;
        let mut policy_logits = vec![0.0_f32; n * NUM_ACTIONS];
        let mut p_success = Vec::with_capacity(n);
        let mut rem_steps = Vec::with_capacity(n);
        let mut expected_quality_ratio = Vec::with_capacity(n);
        if n == 0 {
            return BatchOutput {
                policy_logits,
                p_success,
                rem_steps,
                expected_quality_ratio,
            };
        }
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let sc = &mut *sc;
            sc.ensure(n, d, vh.max(d + POLICY_DIM));
            self.projection.forward(features, n, &mut sc.h);
            for block in &self.blocks {
                block.norm.forward_copy(&sc.h, &mut sc.tmp1, n);
                block.fc1.forward(&sc.tmp1, n, &mut sc.tmp2);
                silu_inplace(&mut sc.tmp2);
                block.fc2.forward(&sc.tmp2, n, &mut sc.tmp1);
                for (x, y) in sc.h.iter_mut().zip(&sc.tmp1) {
                    *x += y;
                }
            }
            // Policy branch: LayerNorm(d) -> SiLU -> Linear(d, NUM_ACTIONS)
            self.p_norm.forward_copy(&sc.h, &mut sc.tmp1, n);
            silu_inplace(&mut sc.tmp1);
            self.p_head.forward(&sc.tmp1, n, &mut policy_logits);

            // Value branch: concat([SiLU(v_norm(h)), x]) -> Linear(d+128, vh) -> SiLU -> Linear(vh, 4)
            self.v_norm.forward_copy(&sc.h, &mut sc.tmp1, n);
            silu_inplace(&mut sc.tmp1);
            let vin_dim = d + POLICY_DIM;
            let vin_len = n * vin_dim;
            let v_in = &mut sc.head_mid[..vin_len];
            for i in 0..n {
                let dst = &mut v_in[i * vin_dim..(i + 1) * vin_dim];
                dst[..d].copy_from_slice(&sc.tmp1[i * d..(i + 1) * d]);
                dst[d..].copy_from_slice(&features[i * POLICY_DIM..(i + 1) * POLICY_DIM]);
            }
            let mut v_mid = vec![0.0_f32; n * vh];
            self.v_fc1.forward(v_in, n, &mut v_mid);
            silu_inplace(&mut v_mid);
            let mut v_out = vec![0.0_f32; n * 4];
            self.v_fc2.forward(&v_mid, n, &mut v_out);
            for row in v_out.chunks_exact(4) {
                p_success.push(sigmoid(row[1]));
                expected_quality_ratio.push(row[2].clamp(0., 1.));
                rem_steps.push((40. * row[3]).max(0.));
            }
        });
        BatchOutput {
            policy_logits,
            p_success,
            rem_steps,
            expected_quality_ratio,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub model_name: String,
    pub schema: String,
    pub encoder: String,
    pub backend: String,
    pub sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;

    /// Serialize an all-zero `hidden_dim=16, num_blocks=1, value_hidden=8` model.
    fn policy_v2_bytes(extra: &[&str]) -> Vec<u8> {
        const D: usize = 16;
        const VH: usize = 8;
        let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
        for (prefix, out, input) in [
            ("proj", D, POLICY_DIM),
            ("blocks.0.fc.1", D, D),
            ("blocks.0.fc.3", D, D),
            ("p_head.2", NUM_ACTIONS, D),
            ("v_mlp.0", VH, D + POLICY_DIM),
            ("v_mlp.2", 4, VH),
        ] {
            shapes.push((format!("{prefix}.weight"), vec![out, input]));
            shapes.push((format!("{prefix}.bias"), vec![out]));
        }
        for prefix in ["blocks.0.fc.0", "p_head.0", "v_norm"] {
            shapes.push((format!("{prefix}.weight"), vec![D]));
            shapes.push((format!("{prefix}.bias"), vec![D]));
        }
        shapes.extend(extra.iter().map(|name| ((*name).to_string(), vec![D])));

        let zeros = vec![0_u8; 4 * D * (D + POLICY_DIM)];
        let tensors = shapes.into_iter().map(|(name, shape)| {
            let len = 4 * shape.iter().product::<usize>();
            let view = TensorView::new(safetensors::Dtype::F32, shape, &zeros[..len]).unwrap();
            (name, view)
        });
        let metadata: HashMap<String, String> = [
            ("schema", POLICY_SCHEMA_V2),
            ("encoder", "policy128_v2"),
            ("input_dim", "128"),
            ("num_actions", "38"),
            ("hidden_dim", "16"),
            ("num_blocks", "1"),
            ("value_hidden", "8"),
            ("rules_version", craftzero_core::RULES_VERSION),
            ("step_penalty", "0.001"),
            ("max_remaining_steps_scale", "40.0"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        safetensors::serialize(tensors, &Some(metadata)).unwrap()
    }

    fn load(tag: &str, bytes: &[u8]) -> Result<SafetensorsMlp> {
        let path = std::env::temp_dir().join(format!(
            "craftzero-nn-v2-{tag}-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let model = SafetensorsMlp::load(&path);
        std::fs::remove_file(&path).unwrap();
        model
    }

    #[test]
    fn policy_v2_rejects_unexpected_tensors() {
        let model = load("valid", &policy_v2_bytes(&[])).unwrap();
        assert_eq!(model.model_info().schema, POLICY_SCHEMA_V2);
        let out = model.forward_batch(&[0.0; 2 * POLICY_DIM], 2);
        assert_eq!(out.policy_logits.len(), 2 * NUM_ACTIONS);
        assert_eq!(out.p_success, [0.5, 0.5]);

        // A block beyond `num_blocks` and an unrelated name must both be refused.
        for (tag, name) in [("block", "blocks.1.fc.0.weight"), ("stray", "aux.bias")] {
            let err = load(tag, &policy_v2_bytes(&[name]))
                .err()
                .expect("extra tensor must be rejected")
                .to_string();
            assert!(err.contains("unexpected tensors"), "{err}");
            assert!(err.contains(name), "{err}");
        }
    }
}
