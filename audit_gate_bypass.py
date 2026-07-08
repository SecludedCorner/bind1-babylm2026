"""
Post-training gate audit (the check that caught the v1 bypass): measures the consistency
gate v, trust tau, role entropy, and per-iteration state movement of an exported loop model
on real corpus data. If v~1 and |dh|/|h|~0 (v1-style gated update), the bind+core loop is
BYPASSED and any "loop architecture" claim about that checkpoint is decorative.

Paper recommendation (draft \S4b): report these statistics for any gated architectural
component before claiming it contributes. Known failure class: Hutchins et al. 2022
(Block-Recurrent Transformers) "the model learns to completely ignore the recurrent state".

Usage: python audit_gate_bypass.py <hf_model_dir>     e.g.  python audit_gate_bypass.py ../alaya-strict-small/hf_loop_full
"""
import os, sys, numpy as np, torch

assert len(sys.argv) >= 2, "usage: python audit_gate_bypass.py <hf_model_dir>"
HF = os.path.abspath(sys.argv[1])
_ROOT = os.environ.get("BABYLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKBIN = os.environ.get("BABYLM_TOKBIN", os.path.join(_ROOT, "alaya-strict-small", "tokens_u16.bin"))
sys.path.insert(0, HF)   # use the model dir's own frozen modeling file
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained(HF, trust_remote_code=True).eval()
bb = m.backbone
arch = m.config.arch
toks = np.fromfile(TOKBIN, dtype=np.uint16).astype(np.int64)
torch.manual_seed(0)
SEQ, B = 256, 8
idx = torch.randint(0, (len(toks) - 1) // SEQ, (B,))
x = torch.stack([torch.from_numpy(toks[i * SEQ:(i + 1) * SEQ]) for i in idx.tolist()])

from modeling_babylm import build_rope
print(f"arch={arch}  auditing {HF}")
with torch.no_grad():
    cos, sin = build_rope(x.shape[1], bb.d // bb.nh, x.device)
    h = bb.emb(x)
    for b in bb.inb: h = b(h, cos, sin)
    v = torch.full_like(h[..., :1], 0.5)
    a_prev = None
    for t in range(bb.T):
        if arch == "loop2":
            z, a, tau = bb.bind(h, v)
        else:   # v1 legacy
            z = bb.bind(h)
            a = torch.softmax(bb.bind.role(h), dim=-1)
            tau = torch.sigmoid(bb.bind.trust(h))
        h2 = z
        for b in bb.core: h2 = b(h2, cos, sin)
        v = torch.sigmoid(bb.vhead(h2))
        H = (-(a.clamp_min(1e-9).log() * a).sum(-1)).mean()
        db = 0.0 if a_prev is None else (a - a_prev).abs().mean().item()
        if arch == "loop2":
            dh = (h2 - h).norm() / h.norm()   # state moves through the loop by design
            h = h2
        else:
            dh = ((1.0 - v) * (h2 - h)).norm() / h.norm()
            h = h + (1.0 - v) * (h2 - h)
        a_prev = a
        print(f"iter {t}: v mean={v.mean():.4f} min={v.min():.4f} | tau mean={tau.mean():.4f} | role-entropy {H:.3f} (max 2.773) | dBind {db:.5f} | state-move |dh|/|h|={dh:.5f}")
    if arch == "loop2":
        print(f"learned edges: v_gain={bb.bind.v_gain.item():+.4f} role_scale={bb.bind.role_scale.item():.4f} vasana(range)=[{bb.bind.vasana.min():.3f},{bb.bind.vasana.max():.3f}]")
print("bypass check: v~1 with state-move~0 on the v1 gated update = loop DECORATIVE (see paper §4b).")
