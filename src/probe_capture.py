"""Activation capture for the Flex-pi wrist-height probing project.

Copied into the repo as src/flexpi/_probe_capture.py by patch_capture.py.
It is switched on only when the environment variable FLEXPI_CAPTURE_DIR is set;
otherwise every function returns immediately and the eval runs as before.

What one episode file holds (torch.save, one .pt file per episode):
  meta     : task, episode index, regime flags, layers, stream order, timing
  steps    : env step t for every logged observation (int array)
  lowdim   : {obs key: array [n_steps, dim]} for every small vector in the
             observation (robot0_eef_pos, robot0_gripper_qpos, object poses ...)
  actions  : {"t": [n], "a": [n, 7]} the command sent to env.step at each t
  samples  : one entry per model call (one per replan):
               t          env step of the observation the model saw
               sub_lens   token counts per stream, in the order [RGB, DINO, pointmap]
               tokens     {layer name: bf16 tensor [S, D]} observed-frame tokens
                          "in"  = entering the trunk (before block 0)
                          "b06" = output of block 6, and so on
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

LAYERS = (6, 15, 24, 29)          # block outputs to save, plus "in"
STREAM_ORDER = ("rgb", "dino", "pointmap")
_MAX_LOWDIM = 64                  # obs entries larger than this (images) are skipped


class _State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.episode = None       # dict while an episode is running
        self.step = None          # env step of the most recent observation


_S = _State()


def active() -> bool:
    return bool(os.environ.get("FLEXPI_CAPTURE_DIR"))


def _out_dir() -> Path:
    p = Path(os.environ["FLEXPI_CAPTURE_DIR"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def start_episode(task_description: str, episode_idx: int, cfg=None) -> None:
    if not active():
        return
    ev = {}
    try:
        ev = dict(cfg.EVALUATION) if cfg is not None else {}
    except Exception:
        ev = {}
    regime = {k: os.environ.get(k) for k in (
        "INFER_JOINT_VIDEO", "INFER_JOINT_DINO", "INFER_JOINT_POINTMAP",
        "INFER_PRESENT_VIDEO", "INFER_PRESENT_DINO", "INFER_PRESENT_POINTMAP")}
    for k in list(ev):
        if str(k).startswith("infer_"):
            regime["cfg." + str(k)] = str(ev[k])
    _S.episode = {
        "meta": {
            "task_suite": os.environ.get("TASK_SUITE_NAME") or str(ev.get("task_suite_name")),
            "task_id": int(os.environ.get("TASK_ID", ev.get("task_id", -1)) or -1),
            "task_description": task_description,
            "episode_idx": int(episode_idx),
            "seed": None if cfg is None or cfg.get("seed") is None else int(cfg.seed),
            "regime": regime,
            "layers": ["in"] + [f"b{i:02d}" for i in LAYERS],
            "stream_order": list(STREAM_ORDER),
            "t_start": time.time(),
        },
        "steps": [],
        "lowdim": {},
        "actions": {"t": [], "a": []},
        "samples": [],
    }
    _S.step = None


def log_step(t: int, obs: dict) -> None:
    """Record every small vector in the observation at env step t."""
    if not active() or _S.episode is None:
        return
    ep = _S.episode
    ep["steps"].append(int(t))
    n = len(ep["steps"])
    for k, v in obs.items():
        try:
            a = np.asarray(v)
        except Exception:
            continue
        if a.dtype.kind not in "fiub" or a.ndim > 1 or a.size > _MAX_LOWDIM:
            continue
        a = a.astype(np.float64).reshape(-1)
        col = ep["lowdim"].setdefault(k, [])
        while len(col) < n - 1:               # key appeared late: pad with NaN
            col.append(np.full(a.shape, np.nan))
        col.append(a)
    _S.step = int(t)


def log_action(t: int, action) -> None:
    if not active() or _S.episode is None:
        return
    _S.episode["actions"]["t"].append(int(t))
    _S.episode["actions"]["a"].append(np.asarray(action, dtype=np.float64).reshape(-1))


def record_tokens(layer_tokens: dict, sub_lens) -> None:
    """Called from MoT.prefill_video_cache once per model call."""
    if not active() or _S.episode is None:
        return                                # warm-up calls outside an episode
    _S.episode["samples"].append({
        "t": _S.step,
        "sub_lens": None if sub_lens is None else [int(s) for s in sub_lens],
        "tokens": {k: v for k, v in layer_tokens.items()},
    })


def end_episode(final_obs: dict, final_t: int, success: bool) -> None:
    if not active() or _S.episode is None:
        return
    log_step(final_t, final_obs)
    ep = _S.episode
    ep["meta"]["t_end"] = time.time()
    ep["meta"]["seconds"] = ep["meta"]["t_end"] - ep["meta"]["t_start"]
    ep["meta"]["success"] = bool(success)
    ep["meta"]["n_samples"] = len(ep["samples"])
    n = len(ep["steps"])
    lowdim = {}
    for k, col in ep["lowdim"].items():
        while len(col) < n:
            col.append(np.full(col[-1].shape, np.nan))
        lowdim[k] = np.stack(col)
    out = {
        "meta": ep["meta"],
        "steps": np.asarray(ep["steps"], dtype=np.int64),
        "lowdim": lowdim,
        "actions": {
            "t": np.asarray(ep["actions"]["t"], dtype=np.int64),
            "a": np.stack(ep["actions"]["a"]) if ep["actions"]["a"] else np.zeros((0, 7)),
        },
        "samples": ep["samples"],
    }
    m = ep["meta"]
    name = f"{m['task_suite']}_t{m['task_id']:02d}_ep{m['episode_idx']:02d}.pt"
    path = _out_dir() / name
    torch.save(out, path)
    print(f"[probe-capture] saved {path.name}: {m['n_samples']} samples, "
          f"{n} steps, success={m['success']}, {m['seconds']:.0f} s, "
          f"{path.stat().st_size / 1e6:.0f} MB", flush=True)
    _S.reset()
