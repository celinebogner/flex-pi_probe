"""Figure: Flex-pi's predicted future pointmap vs ground truth (depth channel).

Usage: python plot_pm.py DUMP_DIR OUT_PNG [REPLAN_INDEX]
Without REPLAN_INDEX, picks the replan where the scene changed most, so the
figure shows something moving. Also prints per-horizon errors across all replans.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dump_dir, out_png = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(dump_dir.glob("replan_*.npz"))
if not files:
    sys.exit(f"No replan_*.npz files in {dump_dir}")

def u8_to_norm(a):            # uint8 [0,255] -> [-1, 1]
    return a.astype(np.float32) / 127.5 - 1.0

def z_metres(norm_xyz, z_min, z_max):   # channel 2 = depth, linear in [z_min, z_max]
    return (norm_xyz[..., 2].astype(np.float32) + 1.0) / 2.0 * (z_max - z_min) + z_min

records = []
for f in files:
    d = np.load(f)
    zmin, zmax, ratio = float(d["z_min"]), float(d["z_max"]), int(d["ratio"])
    frames = d["gt_frames"]
    gt = np.stack([z_metres(g, zmin, zmax) for g in d["gt"]])
    pred = np.stack([z_metres(u8_to_norm(d["pred"][i]), zmin, zmax) for i in frames])
    recon = np.stack([z_metres(u8_to_norm(r), zmin, zmax) for r in d["recon"]])
    records.append(dict(file=f.name, frames=frames, ratio=ratio, gt=gt, pred=pred, recon=recon))

# ---- numbers across all replans, per horizon ----
print(f"{len(records)} replans loaded\n")
print("horizon (env steps) | n | model error (cm) | VAE-only error (cm)")
by_h = {}
for r in records:
    for j, fr in enumerate(r["frames"]):
        h = int(fr) * r["ratio"]
        by_h.setdefault(h, []).append((np.abs(r["pred"][j] - r["gt"][j]).mean(),
                                       np.abs(r["recon"][j] - r["gt"][j]).mean()))
for h in sorted(by_h):
    e = np.array(by_h[h]) * 100
    print(f"{h:>19} | {len(e):>2} | {e[:,0].mean():>16.2f} | {e[:,1].mean():>19.2f}")
print("\nErrors are mean absolute depth error over the whole composite image (all camera slots).")

# ---- pick a replan and draw it ----
if len(sys.argv) > 3:
    r = records[int(sys.argv[3])]
else:
    r = max((x for x in records if len(x["frames"]) > 1),
            key=lambda x: np.abs(x["gt"][-1] - x["gt"][0]).mean(), default=records[0])

n = len(r["frames"])
vmin, vmax = np.percentile(r["gt"], 1), np.percentile(r["gt"], 99)
err = np.abs(r["pred"] - r["gt"])
emax = max(np.percentile(err, 99), 1e-3)

fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 8.6), squeeze=False)
rows = [("Ground truth (sim)", r["gt"], "turbo", vmin, vmax),
        ("Flex-π prediction", r["pred"], "turbo", vmin, vmax),
        ("|error|", err, "magma", 0, emax)]
for i, (label, data, cmap, lo, hi) in enumerate(rows):
    for j in range(n):
        ax = axes[i, j]
        im = ax.imshow(data[j], cmap=cmap, vmin=lo, vmax=hi)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(f"t + {int(r['frames'][j]) * r['ratio']} steps")
        if j == 0:
            ax.set_ylabel(label, fontsize=11)
        if i == 2:
            ax.set_xlabel(f"mean {err[j].mean()*100:.1f} cm")
    fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.85,
                 label="depth (m)" if i < 2 else "abs. error (m)")
fig.suptitle(f"Predicted vs. ground-truth depth, {r['file']}", fontsize=12)
fig.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {out_png}  (replan {r['file']})")
