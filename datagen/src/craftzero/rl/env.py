"""Typed binding to the native vector environment in craftzero-bench."""

import ctypes as ct
import json
import math
import os
import sys
from pathlib import Path

import torch

from craftzero.pipeline.artifacts import canonical
from craftzero.pipeline.evaluation import benchmark_case, with_step_limit
from craftzero.v4.sampling import context, read_cases, verify_case

from .options import DEFAULT_QUALITY_CEILING

INPUTS = 128
ACTIONS = 38
STATS = INPUTS + ACTIONS
STRIDE = STATS + 10


def native_path():
    name = {
        "win32": "craftzero_env.dll",
        "darwin": "libcraftzero_env.dylib",
        "linux": "libcraftzero_env.so",
    }[sys.platform]
    return Path(os.environ.get("CARGO_TARGET_DIR", "inference/target")) / "release" / name


def scenario_bytes(folder: Path, split: str):
    (rows,) = read_cases(folder, split)
    for row in rows:
        verify_case(row)
    return canonical([benchmark_case(row, context(row)) for row in rows]).encode()


def at_limit(data: bytes, max_steps: int) -> bytes:
    """Change only the safety limit after verifying the original frozen input."""
    if max_steps == 80:
        return data
    return canonical(with_step_limit(json.loads(data), max_steps)).encode()


def validate_ceiling(value, synthetic, long_progress, leveling):
    stored = ct.c_float(value).value
    if not math.isfinite(stored) or stored <= ct.c_float(0.6).value:
        raise ValueError("Quality ceiling must be finite and greater than 0.6 in float32")
    if value != DEFAULT_QUALITY_CEILING and (synthetic <= 0 or long_progress + leveling >= 1):
        raise ValueError("Quality ceiling requires ordinary synthetic tasks")


class VectorEnv:
    """Each validation lane plays exactly one game, in seed-major order."""

    ptr = None

    def __init__(
        self,
        cases: bytes,
        n: int,
        seed: int,
        *,
        training: bool,
        difficulty=1.0,
        synthetic=0.0,
        pinned=False,
        long_progress=0.0,
        leveling=0.0,
        quality_ceiling=DEFAULT_QUALITY_CEILING,
        hard_replay=0.0,
        replay_indices=(),
        feature_version=1,
        condition_dropout=0.0,
        normal_jitter=0.0,
        path=None,
    ):
        self.n = n
        self.buf = torch.empty((n, STRIDE), dtype=torch.float32, pin_memory=pinned)
        self.lib = lib = ct.CDLL(str((path or native_path()).resolve()))
        void, size, real = ct.c_void_p, ct.c_size_t, ct.c_float
        lib.cz_env_create.argtypes = [ct.c_char_p, size, size, ct.c_uint64, ct.c_bool, real, real]
        lib.cz_env_create.restype = void
        lib.cz_env_tick.argtypes = [void, void, void, size, size, real, real]
        lib.cz_env_tick.restype = ct.c_int
        lib.cz_env_free.argtypes = [void]
        lib.cz_env_free.restype = None
        self.long_progress = long_progress
        self.leveling = leveling
        self.hard_replay = hard_replay
        self.feature_version = feature_version
        self.condition_dropout = condition_dropout
        self.normal_jitter = normal_jitter
        if feature_version not in (1, 2):
            raise ValueError("feature_version must be 1 or 2")
        custom_ceiling = quality_ceiling != DEFAULT_QUALITY_CEILING
        has_curriculum = bool(
            hard_replay
            or replay_indices
            or long_progress
            or leveling
            or custom_ceiling
            or condition_dropout
            or normal_jitter
        )
        if has_curriculum or feature_version == 2:
            if has_curriculum and (
                not training
                or not (
                    0 <= long_progress <= 1
                    and 0 <= leveling <= 1
                    and long_progress + leveling <= 1
                    and 0 <= hard_replay <= 1
                    and 0 <= condition_dropout <= 1
                    and 0 <= normal_jitter <= 1
                    and bool(hard_replay) == bool(replay_indices)
                )
            ):
                raise ValueError("Valid curriculum shares apply only to training")
            if long_progress:
                lib.cz_env_long_completed.argtypes = [void]
                lib.cz_env_long_completed.restype = ct.c_uint64
            if leveling:
                lib.cz_env_level_completed.argtypes = [void]
                lib.cz_env_level_completed.restype = ct.c_uint64
            config = dict(
                long_progress=long_progress,
                leveling=leveling,
                feature_version=feature_version,
            )
            if condition_dropout:
                config["condition_dropout"] = condition_dropout
            if normal_jitter:
                config["normal_jitter"] = normal_jitter
            if custom_ceiling:
                validate_ceiling(quality_ceiling, synthetic, long_progress, leveling)
                if not hasattr(lib, "cz_env_quality_ceiling"):
                    raise RuntimeError("Rebuild craftzero-bench --lib for --quality-ceiling")
                lib.cz_env_quality_ceiling.argtypes = [void]
                lib.cz_env_quality_ceiling.restype = real
                config["quality_ceiling"] = quality_ceiling
            if hard_replay:
                lib.cz_env_replay_completed.argtypes = [void]
                lib.cz_env_replay_completed.restype = ct.c_uint64
                config["replay"] = dict(share=hard_replay, indices=replay_indices)
            options = canonical(config)
            prefix = (options[:-1] + ',"cases":').encode()
            cases = prefix + cases + b"}"
        self.ptr = lib.cz_env_create(cases, len(cases), n, seed, training, difficulty, synthetic)
        if not self.ptr:
            raise ValueError("Invalid contexts or non-training partition supplied to the learner")
        if custom_ceiling and lib.cz_env_quality_ceiling(self.ptr) != real(quality_ceiling).value:
            self.close()
            raise RuntimeError("Native environment rejected the requested quality ceiling")
        try:
            self.step(None)
            # Before the first action every lane must have its whole budget.
            # Older native libraries always divided by 80, even for 128-step games.
            if feature_version == 2:
                if not torch.all(self.buf[:, 15] == 0) or not torch.all(self.buf[:, 57] == 0):
                    raise RuntimeError(
                        "Rebuild craftzero-bench --lib for policy128_v2 (x[15] and x[57] must be 0)"
                    )
            elif not torch.all(self.buf[:, 15] == 1):
                raise RuntimeError("Rebuild craftzero-bench --lib for normalized remaining time")
        except BaseException:
            self.close()
            raise

    def step(self, actions, difficulty=1.0, synthetic=0.0):
        if actions is not None and (
            actions.device.type != "cpu"
            or actions.dtype != torch.uint8
            or actions.shape != (self.n,)
            or not actions.is_contiguous()
        ):
            raise ValueError("Native batch requires N contiguous uint8 actions on the host")
        code = self.lib.cz_env_tick(
            self.ptr,
            None if actions is None else actions.data_ptr(),
            self.buf.data_ptr(),
            self.n,
            STRIDE,
            difficulty,
            synthetic,
        )
        if code != 0:
            raise RuntimeError(f"Invalid native action or buffer (code {code})")
        return self.buf

    def completed_long(self):
        if self.ptr is None:
            raise RuntimeError("Environment already closed")
        return self.lib.cz_env_long_completed(self.ptr) if self.long_progress else 0

    def completed_leveling(self):
        if self.ptr is None:
            raise RuntimeError("Environment already closed")
        return self.lib.cz_env_level_completed(self.ptr) if self.leveling else 0

    def completed_replay(self):
        if self.ptr is None:
            raise RuntimeError("Environment already closed")
        return self.lib.cz_env_replay_completed(self.ptr) if self.hard_replay else 0

    def close(self):
        if self.ptr is not None:
            self.lib.cz_env_free(self.ptr)
            self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
