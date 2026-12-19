"""Patch Flex-pi's LIBERO eval to save predicted vs ground-truth pointmaps.

Active only when the environment variable FLEXPI_DUMP_DIR is set; otherwise the
eval behaves exactly as before. Safe to run more than once.
"""
import sys
from pathlib import Path

target = Path(sys.argv[1] if len(sys.argv) > 1 else
              "/content/flex-pi/experiments/libero/eval_libero_single.py")
src = target.read_text()
MARK = "# ===== [pointmap dump patch] ====="
if MARK in src:
    print("Already patched:", target)
    sys.exit(0)

HELPERS = MARK + '''
# Saves at every replan: the decoded predicted pointmap frames, plus the
# ground-truth pointmap composite (and its VAE reconstruction) at the current
# step and at each future step the robot actually reaches before replanning.
import atexit as _pm_atexit

_PM = {"dir": os.environ.get("FLEXPI_DUMP_DIR"), "n": 0, "pending": None}


def _pm_dump_enabled() -> bool:
    return bool(_PM["dir"])


def _pm_gt_composite(model, per_cam_depth):
    """GT pointmap composite in [-1, 1] ([H, W, 3] float) and its VAE recon (uint8)."""
    K = model._resolve_camera_intrinsics(None)
    d4 = {}
    for k, v in per_cam_depth.items():
        v = v.to(device=model.device)
        if v.ndim == 2:
            v = v.unsqueeze(0).unsqueeze(0)
        elif v.ndim == 3:
            v = v.unsqueeze(1)
        d4[k] = v
    with torch.no_grad():
        comp = model.pointmap_encoder.encode_composite(
            per_cam_depth=d4, camera_intrinsics=K, concat_mode="robotwin",
            **model._layout_kwargs(), first_frame_only=True,
        )  # [1, 3, 1, H, W] in [-1, 1]
        recon = model._decode_latents(model._encode_video_latents(comp, tiled=False), tiled=False)[0]
    gt = comp[0, :, 0].float().clamp(-1, 1).permute(1, 2, 0).cpu().numpy()
    return gt.astype(np.float16), np.asarray(recon)


def _pm_flush():
    p = _PM["pending"]
    _PM["pending"] = None
    if p is None:
        return
    out = Path(_PM["dir"])
    out.mkdir(parents=True, exist_ok=True)
    idx = sorted(p["gt"])
    np.savez_compressed(
        out / f"replan_{_PM['n']:04d}.npz",
        pred=p["pred"],                                   # [F, H, W, 3] uint8, all predicted frames
        gt_frames=np.array(idx),                          # which predicted frames have GT
        gt=np.stack([p["gt"][i] for i in idx]),           # [n, H, W, 3] float16 in [-1, 1]
        recon=np.stack([p["recon"][i] for i in idx]),     # [n, H, W, 3] uint8, GT through the VAE
        latents=p["latents"],                             # raw predicted pointmap latents
        ratio=p["ratio"], z_min=p["z_min"], z_max=p["z_max"],
    )
    _PM["n"] += 1


_pm_atexit.register(_pm_flush)


def _pm_on_replan(pred, infer_kwargs, model, cfg):
    if not _pm_dump_enabled():
        return
    _pm_flush()  # save the previous replan's record first
    lat = pred.get("pointmap_latents")
    if lat is None:
        print("[pm-dump] WARNING: no pointmap_latents returned; is INFER_JOINT_POINTMAP true?")
        return
    with torch.no_grad():
        frames = model._decode_latents(
            lat.to(device=model.device, dtype=model.torch_dtype), tiled=False,
        )
    gt0, rc0 = _pm_gt_composite(model, infer_kwargs["per_cam_depth"])
    enc = model.pointmap_encoder
    _PM["pending"] = {
        "pred": np.stack([np.asarray(f) for f in frames]),
        "gt": {0: gt0}, "recon": {0: rc0}, "k": 0,
        "latents": lat.to(torch.float16).numpy(),
        "ratio": int(cfg.data.train.action_video_freq_ratio),
        "z_min": float(enc.pt_min[0, 2, 0, 0].item()),
        "z_max": float(enc.pt_max[0, 2, 0, 0].item()),
    }
    if _PM["n"] == 0:
        print(f"[pm-dump] saving pointmaps to {_PM['dir']}: "
              f"{len(frames)} predicted frames per replan, one every {_PM['pending']['ratio']} env steps")


def _pm_after_step(obs, env, model, cfg, done):
    p = _PM["pending"]
    if p is None:
        return
    p["k"] += 1
    frame = p["k"] // p["ratio"]
    if p["k"] % p["ratio"] == 0 and frame < len(p["pred"]):
        depth = _extract_per_cam_depth_for_model(
            obs=obs, env=env, target_hw=_per_cam_depth_target_hw(cfg), device=str(model.device),
        )
        p["gt"][frame], p["recon"][frame] = _pm_gt_composite(model, depth)
    if done:
        _pm_flush()
# ===== [end pointmap dump patch] =====


'''

edits = [
    # 1. helpers, placed just before _predict_action_chunk
    ("def _predict_action_chunk(\n", HELPERS + "def _predict_action_chunk(\n"),
    # 2. ask infer_action for the predicted stream latents, then record them
    ("        else:\n            pred = model.infer_action(**infer_kwargs)\n",
     "        else:\n"
     "            if _pm_dump_enabled() and \"return_stream_latents\" in _infer_sig:\n"
     "                infer_kwargs[\"return_stream_latents\"] = True\n"
     "            pred = model.infer_action(**infer_kwargs)\n"
     "            _pm_on_replan(pred, infer_kwargs, model, cfg)\n"),
    # 3. after each real env step, capture GT at the predicted frames' times
    ("        obs, _, done, _ = env.step(pending_actions.pop(0))\n",
     "        obs, _, done, _ = env.step(pending_actions.pop(0))\n"
     "        if _pm_dump_enabled():\n"
     "            _pm_after_step(obs, env, model, cfg, done)\n"),
]
for old, new in edits:
    n = src.count(old)
    if n != 1:
        sys.exit(f"Patch FAILED: expected 1 match, found {n} for:\n{old}\nNothing was changed.")
for old, new in edits:
    src = src.replace(old, new)

backup = target.with_suffix(".py.orig")
backup.write_text(target.read_text())
target.write_text(src)
print("Patched:", target, "(original saved as", backup.name + ")")
