use std::cell::RefCell;
use std::path::Path;

use anyhow::{Context, Result, bail};
use gemm::Parallelism;
use safetensors::SafeTensors;
use serde::Serialize;
use sha2::{Digest, Sha256};

use craftzero_core::{FEATURE_DIM, NUM_ACTIONS};

use crate::{BatchOutput, ModelInfo, NeuralBackend};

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
            bail!("bias len mismatch for '{b_name}': {} != {out_dim}", bias.len());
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

/// Pure-Rust zero-DLL SIMD MLP backend for `exit44_soup` (`cz-v4.1`, `CraftResNetMLP`).
pub struct SafetensorsMlp {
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
        if 8 + header_len > bytes.len() {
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

        Ok(Self {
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
        })
    }
}

impl NeuralBackend for SafetensorsMlp {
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
                blk.norm.forward_copy(&sc.h[..bd], &mut sc.tmp1[..bd], batch_size);
                blk.fc1.forward(&sc.tmp1[..bd], batch_size, &mut sc.tmp2[..bd]);
                silu_inplace(&mut sc.tmp2[..bd]);
                blk.fc2.forward(&sc.tmp2[..bd], batch_size, &mut sc.tmp1[..bd]);
                for i in 0..bd {
                    sc.h[i] += sc.tmp1[i];
                }
            }

            // Final norm
            self.final_norm.forward_inplace(&mut sc.h[..bd], batch_size);

            // Policy head
            self.policy_fc0.forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.policy_fc2.forward(&sc.head_mid[..bh], batch_size, &mut policy_logits);

            // Value head -> p_success = sigmoid(logit)
            self.value_fc0.forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.value_fc2.forward(&sc.head_mid[..bh], batch_size, &mut sc.val_out[..batch_size]);
            for i in 0..batch_size {
                p_success[i] = sigmoid(sc.val_out[i]).clamp(0.0, 1.0);
            }

            // Aux head -> expected_quality_ratio = sigmoid(aux[:, 1])
            self.aux_fc0.forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.aux_fc2.forward(&sc.head_mid[..bh], batch_size, &mut sc.aux_out[..batch_size * 2]);
            for i in 0..batch_size {
                expected_quality_ratio[i] = sigmoid(sc.aux_out[i * 2 + 1]).clamp(0.0, 1.0);
            }

            // Rem steps head -> softplus(raw).clamp(0.0, 2 * max_rem_scale)
            self.rem_fc0.forward(&sc.h[..bd], batch_size, &mut sc.head_mid[..bh]);
            silu_inplace(&mut sc.head_mid[..bh]);
            self.rem_fc2.forward(&sc.head_mid[..bh], batch_size, &mut sc.rem_out[..batch_size]);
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

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub model_name: String,
    pub schema: String,
    pub encoder: String,
    pub backend: String,
    pub sha256: String,
}
