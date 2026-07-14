"""
Build the two pre-registered single-component ablation variants of the loop2 entry
(paper §3 falsifier): (a) T=1 — same weights, loop iterated once; (b) severed —
v_gain zeroed = the verdict-to-trust (verdict->trust) edge cut. Prediction: both degrade
entity tracking; if a severed variant matches the full loop, the mesh claim fails.

Usage: python make_ablation_variants.py [SRC_TAG]
  SRC_TAG defaults to loop2_full. Per-seed example:
    python make_ablation_variants.py loop2_full_s1
      reads  hf_loop2_full_s1
      writes hf_loop2_T1_s1  and  hf_loop2_sever_s1
  (dst names derive by replacing 'full' -> 'T1'/'sever'; if 'full' absent, suffix is appended.)
"""
import os, sys, json, shutil
from safetensors.torch import load_file, save_file

_ROOT = os.environ.get("BABYLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("BABYLM_WORK", os.path.join(_ROOT, "alaya-strict-small"))
SRC_TAG = sys.argv[1] if len(sys.argv) > 1 else "loop2_full"
SRC = os.path.join(WORK, "hf_" + SRC_TAG)
assert os.path.exists(SRC), f"{SRC} missing (export the loop model first)"

def _dst(kind):   # kind in {'T1','sever'}
    return ("hf_" + SRC_TAG.replace("full", kind)) if "full" in SRC_TAG else f"hf_{SRC_TAG}_{kind}"

def clone(dst_name, mutate_cfg=None, mutate_sd=None):
    dst = os.path.join(WORK, dst_name)
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(SRC, dst)
    if mutate_cfg:
        p = os.path.join(dst, "config.json")
        cfg = json.load(open(p, encoding="utf-8")); mutate_cfg(cfg)
        json.dump(cfg, open(p, "w", encoding="utf-8"), indent=2)
    if mutate_sd:
        p = os.path.join(dst, "model.safetensors")
        sd = load_file(p); mutate_sd(sd); save_file(sd, p)
    print("built", dst)

# (a) T=1: config-only change; weights identical
clone(_dst("T1"), mutate_cfg=lambda c: c.update({"T": 1}))

# (b) severed verdict->trust edge: zero the learned v_gain scalar (was +0.51 after training)
def sever(sd):
    k = "backbone.bind.v_gain"
    assert k in sd, f"{k} missing; keys sample: {list(sd)[:5]}"
    print(f"  v_gain before: {sd[k].item():+.4f} -> 0.0")
    sd[k] = sd[k] * 0.0
clone(_dst("sever"), mutate_sd=sever)
