"""Install the activation-capture hooks into the Flex-pi repo.

Run after patch_pm.py and patch_t5_offload.py:  python3 /content/patch_capture.py
Safe to rerun: each file is patched only once. Every edit is checked against an
anchor that must appear exactly once; if one is missing, nothing in that file
is changed and the script says which anchor failed.

Edits:
  1. src/flexpi/_probe_capture.py     <- copy of probe_capture.py (next to this script)
  2. src/flexpi/models/mot.py         prefill_video_cache saves the observed-frame
                                      tokens entering the trunk and after blocks 6/15/24/29
  3. experiments/libero/eval_libero_single.py
                                      episode start/end, the observation at every env
                                      step, and the action sent at every step
The hooks do nothing unless FLEXPI_CAPTURE_DIR is set.
"""
import shutil
import sys
from pathlib import Path

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/flex-pi")
HERE = Path(__file__).resolve().parent
MARK = "# [probe capture patch]"


def patch_file(path: Path, edits, optional=()):
    s = path.read_text()
    if MARK in s:
        print(f"Already patched: {path}")
        return True
    new = s
    for i, (old, rep) in enumerate(edits):
        n = new.count(old)
        if n != 1:
            if i in optional:
                print(f"  skipped optional edit {i} in {path.name} (anchor found {n} times)")
                continue
            print(f"FAILED: {path.name}, edit {i}: anchor found {n} times, expected 1.\n"
                  f"  Anchor starts: {old[:70]!r}\n  Nothing in this file was changed.")
            return False
        new = new.replace(old, rep)
    backup = path.with_suffix(path.suffix + ".precapture")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(new)
    print(f"Patched (capture): {path}")
    return True


# 1. the capture module
src = HERE / "probe_capture.py"
dst = REPO / "src/flexpi/_probe_capture.py"
shutil.copy2(src, dst)
print(f"Copied {src.name} -> {dst}")

# 2. mot.py: hook prefill_video_cache
mot_edits = [
    ("import torch\n",
     "import torch\n" + MARK + "\nfrom flexpi import _probe_capture\n"),
    ('        expert = self.mixtures["video"]\n'
     '        x = video_tokens\n'
     '        kv_cache: list[dict[str, torch.Tensor]] = []\n',
     '        expert = self.mixtures["video"]\n'
     '        x = video_tokens\n'
     '        kv_cache: list[dict[str, torch.Tensor]] = []\n'
     '        _cap_on = _probe_capture.active()\n'
     '        _cap = {"in": x[0].detach().cpu()} if _cap_on else None\n'),
    ('                context_payload=video_context_payload,\n'
     '            )\n'
     '            kv_cache.append({"k": k, "v": v})\n'
     '        return kv_cache\n',
     '                context_payload=video_context_payload,\n'
     '            )\n'
     '            kv_cache.append({"k": k, "v": v})\n'
     '            if _cap_on and layer_idx in _probe_capture.LAYERS:\n'
     '                _cap[f"b{layer_idx:02d}"] = x[0].detach().cpu()\n'
     '        if _cap_on:\n'
     '            _probe_capture.record_tokens(_cap, video_sub_stream_lens)\n'
     '        return kv_cache\n'),
]
ok_mot = patch_file(REPO / "src/flexpi/models/mot.py", mot_edits)

# 3. eval_libero_single.py: episode bookkeeping
eval_edits = [
    ("import torch\n",
     "import torch\n" + MARK + "\nfrom flexpi import _probe_capture\n"),
    ("    env.reset()\n"
     "    obs = env.set_init_state(initial_state)\n",
     "    env.reset()\n"
     "    obs = env.set_init_state(initial_state)\n"
     "    _probe_capture.start_episode(task_description, episode_idx, cfg)\n"),
    ("        if len(pending_actions) == 0:\n"
     "            action_chunk, imgs, predicted_future_frames = _predict_action_chunk(\n",
     "        _probe_capture.log_step(t, obs)\n"
     "        if len(pending_actions) == 0:\n"
     "            action_chunk, imgs, predicted_future_frames = _predict_action_chunk(\n"),
    ("        obs, _, done, _ = env.step(pending_actions.pop(0))\n",
     "        _probe_act = pending_actions.pop(0)\n"
     "        _probe_capture.log_action(t, _probe_act)\n"
     "        obs, _, done, _ = env.step(_probe_act)\n"),
    ("    pbar.close()\n\n    episode_mean_psnr = (\n",
     "    pbar.close()\n"
     "    _probe_capture.end_episode(obs, t + 1 if done else t, bool(done))\n\n"
     "    episode_mean_psnr = (\n"),
]
ok_eval = patch_file(REPO / "experiments/libero/eval_libero_single.py", eval_edits, optional=(3,))

print("\nCAPTURE PATCH OK" if ok_mot and ok_eval else "\nCAPTURE PATCH FAILED")
