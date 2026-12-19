"""Patch Flex-pi's LIBERO eval to keep the T5 text encoder on the CPU.

Lets the eval fit on a 24 GB GPU such as the L4. Mirrors what Flex-pi's own
RoboTwin eval does with EVALUATION.offload_text_encoder=true. Also caches the
encoded prompt, since it's the same at every replan and CPU encoding is slow.

Active only when the environment variable FLEXPI_OFFLOAD_T5=1 is set;
otherwise the eval behaves exactly as before. Safe to run more than once.
"""
import sys
from pathlib import Path

target = Path(sys.argv[1] if len(sys.argv) > 1 else
              "/content/flex-pi/experiments/libero/eval_libero_single.py")
src = target.read_text()
MARK = "# ===== [T5 offload patch] ====="
if MARK in src:
    print("Already patched (T5 offload):", target)
    sys.exit(0)

OLD = (
    "    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)\n"
    "    _load_model_checkpoint(model, str(cfg.ckpt))\n"
    "    model = model.to(model_device).eval()\n"
)
NEW = (
    "    " + MARK + "\n"
    "    _offload_t5 = os.environ.get(\"FLEXPI_OFFLOAD_T5\") == \"1\"\n"
    "    if _offload_t5:\n"
    "        # Same steps as experiments/robotwin/flexpi_policy/deploy_policy.py\n"
    "        _model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))\n"
    "        _model_cfg.load_text_encoder = False\n"
    "        model = instantiate(_model_cfg, model_dtype=model_dtype, device=model_device)\n"
    "    else:\n"
    "        model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)\n"
    "    _load_model_checkpoint(model, str(cfg.ckpt))\n"
    "    if _offload_t5:\n"
    "        from flexpi.models.helpers.loader import load_text_encoder_to_device\n"
    "        _te, _tok = load_text_encoder_to_device(\n"
    "            device=\"cpu\",\n"
    "            torch_dtype=getattr(torch, model_dtype) if isinstance(model_dtype, str) else model_dtype,\n"
    "            model_id=_model_cfg.get(\"model_id\", \"Wan-AI/Wan2.2-TI2V-5B\"),\n"
    "            tokenizer_model_id=_model_cfg.get(\"tokenizer_model_id\", \"Wan-AI/Wan2.1-T2V-1.3B\"),\n"
    "            tokenizer_max_len=int(_model_cfg.get(\"tokenizer_max_len\", 512)),\n"
    "        )\n"
    "        model.text_encoder = _te\n"
    "        model.tokenizer = _tok\n"
    "        model.offload_text_encoder = True\n"
    "        # The prompt never changes within a task, so encode it once.\n"
    "        _orig_encode_prompt = model.encode_prompt\n"
    "        _prompt_cache = {}\n"
    "        def _cached_encode_prompt(prompt):\n"
    "            key = prompt if isinstance(prompt, str) else tuple(prompt)\n"
    "            if key not in _prompt_cache:\n"
    "                _prompt_cache[key] = _orig_encode_prompt(prompt)\n"
    "            return _prompt_cache[key]\n"
    "        model.encode_prompt = _cached_encode_prompt\n"
    "        print(\"[t5-offload] T5 text encoder kept on CPU; prompt encodings cached.\")\n"
    "    model = model.to(model_device).eval()\n"
    "    # ===== [end T5 offload patch] =====\n"
)
n = src.count(OLD)
if n != 1:
    sys.exit(f"T5 offload patch FAILED: expected 1 match, found {n}. Nothing was changed.")
backup = target.with_suffix(".py.pre_t5")
backup.write_text(src)
target.write_text(src.replace(OLD, NEW))
print("Patched (T5 offload):", target)
