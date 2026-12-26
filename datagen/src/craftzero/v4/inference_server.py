"""Cross-process dynamic micro-batching inference server for V4.1+ ExIt self-play."""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from craftzero.model.encoder import O1LookupMetrics, StateEncoder
from craftzero.model.evaluator import masked_softmax
from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.search.low_gear import O1OracleMetricsCache
from craftzero.search.mpc import MidstateContinuationOracle
from craftzero.sim.constants import NUM_ACTIONS, Action
from craftzero.sim.recipe import SimContext
from craftzero.sim.state import SimState

_STOP = None


@dataclass(slots=True)
class InferenceStats:
    total_requests: int = 0
    total_rows: int = 0
    total_batches: int = 0
    forward_seconds: float = 0.0

    @property
    def avg_batch_rows(self) -> float:
        return self.total_rows / max(1, self.total_batches)


class InferenceBatchServer:
    """Coalesce inference requests from worker processes onto one model device."""

    def __init__(
        self,
        model: CraftResNetMLP,
        num_workers: int,
        *,
        device: str | torch.device = "cuda",
        max_batch: int = 128,
        max_wait_ms: float = 1.5,
        mp_ctx: mp.context.BaseContext | None = None,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.model_config: NetworkConfig = self.model.config
        self.max_batch = max(1, int(max_batch))
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self.ctx = mp_ctx or mp.get_context("spawn")

        self.req_queue: Any = self.ctx.Queue(maxsize=max(64, num_workers * 8))
        self.resp_queues: list[Any] = [self.ctx.Queue(maxsize=8) for _ in range(num_workers)]
        self.slot_queue: Any = self.ctx.Queue(maxsize=num_workers)
        for wid in range(num_workers):
            self.slot_queue.put(wid)

        self.stats = InferenceStats()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="craftzero-infer-server", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        try:
            self.req_queue.put(_STOP, timeout=2.0)
        except queue.Full:
            pass
        self._thread.join(timeout=10.0)
        self._thread = None

    def __enter__(self) -> InferenceBatchServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    @torch.inference_mode()
    def _run_forward(self, feats: np.ndarray) -> dict[str, np.ndarray]:
        t0 = time.perf_counter()
        x = torch.from_numpy(feats).to(self.device, non_blocking=self.device.type == "cuda")
        out = self.model.forward_heads(x)
        res: dict[str, np.ndarray] = {
            "logits": out.policy_logits.detach().cpu().numpy().astype(np.float32, copy=False),
            "p_success": out.p_success.detach().cpu().numpy().astype(np.float32, copy=False),
            "rem_steps": out.rem_steps.detach().cpu().numpy().astype(np.float32, copy=False),
            "exp_q": out.expected_quality_ratio.detach().cpu().numpy().astype(np.float32, copy=False),
        }
        self.stats.forward_seconds += time.perf_counter() - t0
        return res

    def _serve_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                first = self.req_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is _STOP:
                break

            batch: list[tuple[int, np.ndarray]] = [first]
            total_rows = int(first[1].shape[0])
            deadline = time.perf_counter() + self.max_wait_s

            while total_rows < self.max_batch:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    try:
                        nxt = self.req_queue.get_nowait()
                    except queue.Empty:
                        break
                else:
                    try:
                        nxt = self.req_queue.get(timeout=rem)
                    except queue.Empty:
                        break
                if nxt is _STOP:
                    self._stop_event.set()
                    break
                batch.append(nxt)
                total_rows += int(nxt[1].shape[0])

            try:
                stacked = (
                    batch[0][1]
                    if len(batch) == 1
                    else np.concatenate([item[1] for item in batch], axis=0)
                )
                outputs = self._run_forward(stacked)
                self.stats.total_requests += len(batch)
                self.stats.total_rows += total_rows
                self.stats.total_batches += 1

                offset = 0
                for wid, arr in batch:
                    n = int(arr.shape[0])
                    sliced = {k: v[offset : offset + n].copy() for k, v in outputs.items()}
                    offset += n
                    self.resp_queues[wid].put((True, sliced))
            except Exception as exc:  # pragma: no cover - defensive error propagation
                err = repr(exc)
                for wid, _ in batch:
                    self.resp_queues[wid].put((False, err))


class RemoteNeuralRaphaelEvaluator:
    """Worker-side O(1) evaluator delegating neural forward passes to InferenceBatchServer."""

    def __init__(
        self,
        model_config: NetworkConfig,
        oracle: MidstateContinuationOracle,
        worker_id: int,
        req_queue: Any,
        resp_queue: Any,
        *,
        step_penalty: float | None = None,
        allow_careful_observation: bool = False,
        max_cache_entries: int = 65_536,
    ) -> None:
        self.config = model_config
        self.oracle = oracle
        self.worker_id = int(worker_id)
        self.req_queue = req_queue
        self.resp_queue = resp_queue
        self.step_penalty = (
            float(step_penalty) if step_penalty is not None else float(model_config.step_penalty)
        )
        self.allow_careful_observation = bool(allow_careful_observation)
        self.metrics_cache = O1OracleMetricsCache(
            oracle,
            step_penalty=self.step_penalty,
            max_cache_entries=max_cache_entries,
        )

    def reset_cache(self) -> None:
        self.metrics_cache.reset_cache()

    def query_metrics(self, state: SimState, ctx: SimContext) -> O1LookupMetrics:
        return self.metrics_cache.query_metrics(state, ctx)

    def hard_bounds(self, state: SimState, ctx: SimContext) -> tuple[float | None, float | None]:
        return self.metrics_cache.hard_bounds(state, ctx)

    def evaluate_batch(
        self,
        states: list[SimState],
        ctxs: list[SimContext],
        masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(states)
        if n == 0:
            return (
                np.zeros((0, NUM_ACTIONS), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
            )

        metrics_list = [
            self.metrics_cache.query_metrics(st, ctx) for st, ctx in zip(states, ctxs, strict=True)
        ]
        feats = StateEncoder.encode_batch(states, ctxs, metrics_list).astype(np.float32, copy=False)

        self.req_queue.put((self.worker_id, feats))
        ok, payload = self.resp_queue.get()
        if not ok:
            raise RuntimeError(f"InferenceBatchServer failed: {payload}")

        logits = payload["logits"].astype(np.float32, copy=True)
        if not self.allow_careful_observation:
            co_idx = int(Action.CAREFUL_OBSERVATION)
            for i in range(n):
                if masks[i, co_idx] and int(masks[i].sum()) > 1:
                    logits[i, co_idx] = -25.0
        priors = masked_softmax(logits, masks)

        p_succ_np = np.clip(payload["p_success"], 0.0, 1.0).astype(np.float32)
        rem_np = payload["rem_steps"].astype(np.float32)
        cur_steps = np.array([st.step for st in states], dtype=np.float32)
        slbs = np.array([m.step_lb for m in metrics_list], dtype=np.float32)
        valid_slb = (slbs > 0.0) & (slbs < 255.0)
        eff_rem = np.where(valid_slb, np.maximum(rem_np, slbs), rem_np)
        step_factor = np.clip(1.0 - self.step_penalty * (cur_steps + eff_rem), 0.0, 1.0)
        values = np.clip(p_succ_np * step_factor, 0.0, 1.0).astype(np.float32)
        exp_q_np = np.clip(payload["exp_q"], 0.0, 1.0).astype(np.float32)
        aux = np.stack((p_succ_np, exp_q_np), axis=-1)

        for i, (st, ctx) in enumerate(zip(states, ctxs, strict=True)):
            hb_val, hb_ps = self.hard_bounds(st, ctx)
            if hb_val is not None:
                values[i] = float(hb_val)
                aux[i, 0] = float(hb_ps if hb_ps is not None else hb_val)
                aux[i, 1] = min(1.0, max(st.quality, 0) / float(max(1, ctx.target_quality)))

        return priors, values, aux
