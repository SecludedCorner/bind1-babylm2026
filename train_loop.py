"""
Minimal COMPLETE five-stage reasoning loop (the competition ENTRY = a faithful minimal
instance of the microkernel concept, NOT the amputated plain decoder).

All stages run TOGETHER inside a stock causal forward(), trained with next-token CE only
(no separate/ harmful auxiliary loss). One loop iteration:
  embed  = token embeddings (+ input blocks)
  label = bind a soft logic-role to each position (role codebook)         [Bind]
  trust = a trust weight gating how much the label perturbs inference      [Bind.trust]
  core = a weight-tied shared "reasoning core" inference pass
  verdict = a per-position consistency/confidence signal that DAMPS the update
             (confident positions move less -> "an implicit halt"), and thereby conditions the next re-bind
iterate T times -> output blocks -> next-token logits.

v2 (arch "loop2") — the mechanism is now EXPLICIT and non-bypassable:
  1. verdict->trust edge: trust hears the previous iteration's consistency signal (learned v_gain);
     inconsistent result -> re-bind harder; consistent -> hold (= the halt).
  2. experience prior: a per-role experience prior (vasana, K learned biases) on trust.
  3. overwrite not accumulate: labels are written into a dedicated role slice by convex overwrite
     (role subspace disjoint from content; labels resettable each iteration).
  4. NO state-bypass: h flows THROUGH bind+core every iteration (h<-h2). v1's damped update
     h<-h+(1-v)(h2-h) collapsed to v=1 (audited on the published checkpoint: v=1.0000,
     |dh|/|h|=0.0000 => bind+core were bypassed entirely, gradient dead). The residual stream
     already gives the model "keep h" for free; the explicit bypass was pure degeneracy.
Falsifiable & logged: v_gain, role_scale, per-role vasana, role entropy H_a, per-iteration
binding revision |Δa|, tau, v. If the optimizer leaves a pathway unused, the logs say so and
we report it plainly.

The honest test (per the microkernel thesis "only right together"): compare THIS whole loop
vs the plain-decoder monolith (train_stage1 lambda=0) at matched budget -- NOT component-wise ablation.

Usage: python train_loop.py [DIM] [IN_N] [CORE_N] [OUT_N] [T] [SEQ] [BATCH] [TARGET] [TAG] [CKPT_EVERY]
"""
import os, sys, math, time, json, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # make `from train_stage1 import` work without PYTHONPATH
from train_stage1 import (build_rope, Block, CORPUS, WORK, TOKJSON, TOKBIN,
                          load_lines, enc_sent, pad_batch, pref_acc, c_pron, c_sv, make_pair)

class Bind(nn.Module):            # label (re-stamped) + trust (verdict-driven + experience prior)
    def __init__(self, d, K=16, dr=64):
        super().__init__()
        self.dr = dr
        self.role = nn.Linear(d, K, bias=False)          # label: which logic-role
        self.role_scale = nn.Parameter(torch.ones(1))    # learnable sharpening; if roles stay uniform the optimizer left it =1
        self.R = nn.Parameter(torch.randn(K, dr) * 0.02) # role codebook
        self.trust = nn.Linear(d, 1)                     # trust: how much to commit the binding
        self.v_gain = nn.Parameter(torch.zeros(1))       # verdict->trust edge; 0 at init = no feedback yet
        self.vasana = nn.Parameter(torch.zeros(K))       # experience prior: per-role experience prior on trust
    def forward(self, h, v_prev):
        a = torch.softmax(self.role_scale * self.role(h), dim=-1)  # soft role assignment (no discrete Gumbel)
        lab = a @ self.R
        # trust = state evidence + per-role experience prior (experience prior) + consistency feedback (verdict->trust):
        # low consistency (v_prev<0.5) raises trust in a fresh binding -> re-bind harder;
        # high consistency lowers it -> hold. Signs are learned (v_gain/vasana can go negative).
        tau = torch.sigmoid(self.trust(h) + (a @ self.vasana)[..., None] + self.v_gain * (0.5 - v_prev))
        # overwrite not accumulate: the label is written into a dedicated role slice (convex overwrite),
        # content dims untouched at bind time -> role subspace disjoint from content, labels resettable.
        s = h[..., -self.dr:]
        z = torch.cat([h[..., :-self.dr], (1.0 - tau) * s + tau * lab], dim=-1)
        return z, a, tau

class LoopLM(nn.Module):
    def __init__(self, vocab, d=384, in_n=3, core_n=4, out_n=3, nh=6, T=3, K=16):
        super().__init__()
        hdim = ((int(8/3*d)+63)//64)*64
        self.emb = nn.Embedding(vocab, d)
        self.inb  = nn.ModuleList([Block(d, nh, hdim) for _ in range(in_n)])
        self.core = nn.ModuleList([Block(d, nh, hdim) for _ in range(core_n)])   # weight-tied group, iterated T
        self.outb = nn.ModuleList([Block(d, nh, hdim) for _ in range(out_n)])
        self.bind = Bind(d, K)
        self.vhead = nn.Linear(d, 1)                     # verdict: consistency/confidence
        self.nf = nn.RMSNorm(d); self.head = nn.Linear(d, vocab, bias=False); self.head.weight = self.emb.weight
        self.d = d; self.nh = nh; self.T = T
        nl_eff = in_n + core_n*T + out_n
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02)
        for blk in list(self.inb)+list(self.core)+list(self.outb):
            nn.init.normal_(blk.attn.o.weight, std=0.02/math.sqrt(2*nl_eff))
            nn.init.normal_(blk.mlp.w2.weight, std=0.02/math.sqrt(2*nl_eff))
        nn.init.normal_(self.emb.weight, std=0.02)
    def forward(self, ids, return_stats=False):
        cos, sin = build_rope(ids.shape[1], self.d//self.nh, ids.device)
        h = self.emb(ids)
        for b in self.inb: h = b(h, cos, sin)
        v = torch.full_like(h[..., :1], 0.5)             # verdict starts neutral -> t=0 feedback term = 0
        a_prev = None; stats = []
        for t in range(self.T):                          # the five-stage loop
            z, a, tau = self.bind(h, v)                  # label + trust (trust hears the previous round's verdict)
            h2 = z
            for b in self.core: h2 = b(h2, cos, sin)     # core — always computed, always in the gradient path
            v = torch.sigmoid(self.vhead(h2))            # verdict: consistency verdict, drives next round's trust
            h = h2                                       # state flows THROUGH the loop (no bypass attractor:
                                                         # v1's gated update let the model discard bind+core, v->1 died)
            if return_stats:
                H = (-(a.clamp_min(1e-9).log() * a).sum(-1)).mean().item()   # role-assignment entropy (ln16=2.77 = unused)
                stats.append({"tau": round(tau.mean().item(), 4), "v": round(v.mean().item(), 4), "H_a": round(H, 3),
                              "d_bind": 0.0 if a_prev is None else round((a - a_prev).abs().mean().item(), 5)})
            a_prev = a
        for b in self.outb: h = b(h, cos, sin)
        logits = self.head(self.nf(h))
        return (logits, stats) if return_stats else logits

def main():
    a = sys.argv
    DIM=int(a[1]) if len(a)>1 else 384; IN=int(a[2]) if len(a)>2 else 3; CORE=int(a[3]) if len(a)>3 else 4
    OUT=int(a[4]) if len(a)>4 else 3; T=int(a[5]) if len(a)>5 else 3; SEQ=int(a[6]) if len(a)>6 else 256
    BATCH=int(a[7]) if len(a)>7 else 16; TARGET=int(a[8]) if len(a)>8 else 250000
    TAG=a[9] if len(a)>9 else "loop_probe"; CKPT_EVERY=int(a[10]) if len(a)>10 else 0
    dev="cuda"; SEED=int(os.environ.get("BABYLM_SEED","0")); random.seed(SEED); torch.manual_seed(SEED)
    tok=Tokenizer.from_file(TOKJSON); V=tok.get_vocab_size()
    bos=tok.token_to_id("<bos>"); eos=tok.token_to_id("<eos>"); pad=tok.token_to_id("<pad>")
    assert os.path.exists(TOKBIN), f"{TOKBIN} missing -- run make_tokens.py first"
    toks=np.fromfile(TOKBIN,dtype=np.uint16).astype(np.int64); data=torch.from_numpy(toks); nblk=(len(toks)-1)//SEQ
    assert nblk>0, f"tokens_u16.bin too small ({len(toks)}) for SEQ={SEQ}"
    lines=load_lines(); random.shuffle(lines)
    transfer=[]; scr=[]
    for w in lines:
        if len(transfer)<400:
            p=make_pair(w,[c_pron]);
            if p: transfer.append(p); continue
        if len(scr)<400:
            p=make_pair(w,[c_sv]);
            if p: scr.append(p)
        if len(transfer)>=400 and len(scr)>=400: break
    model=LoopLM(V,DIM,IN,CORE,OUT,6,T,16).to(dev).train()
    # Control experiment E (verdict-authority control): freeze the verdict->trust edge at its zero init
    # to test the training-scaffold hypothesis (edge is inference-inert; does it shape LEARNING?).
    if os.environ.get("BABYLM_FREEZE_VGAIN") == "1":
        model.bind.v_gain.requires_grad_(False)
        print("[E] v_gain FROZEN at 0 for the whole run (training-scaffold control)", flush=True)
    P=sum(p.numel() for p in model.parameters())
    print(f"LoopLM d{DIM} in{IN} core{CORE}(x T{T}) out{OUT} eff-depth{IN+CORE*T+OUT} params={P/1e6:.2f}M | CE seq{SEQ}xb{BATCH}", flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=6e-4,betas=(0.9,0.95),weight_decay=0.01)
    g=torch.Generator().manual_seed(SEED)
    DENSE_CK=1_630_000                                   # ~1M words of the 16.3M-token corpus
    torch.cuda.reset_peak_memory_stats(); t0=time.time(); seen=0; step=0; curve=[]
    next_ck=(DENSE_CK if CKPT_EVERY else 0)
    while seen<TARGET:
        idx=torch.randint(0,nblk,(BATCH,),generator=g)
        x=torch.stack([data[i*SEQ:(i+1)*SEQ+1] for i in idx]).to(dev)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(x[:,:-1]); ce=F.cross_entropy(logits.reshape(-1,V).float(), x[:,1:].reshape(-1))
        opt.zero_grad(set_to_none=True); ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        step+=1; seen+=BATCH*SEQ
        if CKPT_EVERY and seen>=next_ck:
            os.makedirs(WORK+"/ckpt",exist_ok=True); torch.save(model.state_dict(),WORK+f"/ckpt/{TAG}_{seen/1e6:.1f}Mtok.pt")
            print(f"  [ckpt] {TAG}_{seen/1e6:.1f}Mtok.pt",flush=True)
            # competition rule: intermediate checkpoints every 1M words (~1.63M BPE tokens on this
            # corpus) through the first pass of the 10M-word corpus; coarser (CKPT_EVERY) afterwards.
            next_ck += (DENSE_CK if next_ck < 16_300_000 else CKPT_EVERY)
        if step==1 or step%20==0:
            model.eval()
            tr=pref_acc(model,transfer,tok,bos,eos,pad,dev,True); sc=pref_acc(model,scr,tok,bos,eos,pad,dev,True)
            with torch.no_grad():
                _, st = model(x[:,:-1], return_stats=True)   # verdict->trust pathway + binding-revision stats
            model.train(); pk=torch.cuda.max_memory_allocated()/2**20
            vg=model.bind.v_gain.item()
            rec={"step":step,"tok":seen,"ce":round(ce.item(),4),"ppl":round(math.exp(min(ce.item(),20)),1),
                 "pref_transfer_pron":round(tr,3),"pref_train_sv":round(sc,3),"tok_s":round(seen/(time.time()-t0)),"peak_MiB":round(pk),
                 "v_gain":round(vg,4),"loop_stats":st}
            curve.append(rec)
            taus="/".join(f"{s['tau']:.3f}" for s in st); db="/".join(f"{s['d_bind']:.4f}" for s in st[1:])
            vs="/".join(f"{s['v']:.3f}" for s in st); rs=model.bind.role_scale.item()
            print(f"[{TAG}] st{step:4d} {seen/1e6:5.2f}M ce {ce.item():.3f} ppl {rec['ppl']:7.1f} | prefAcc transfer(pron,HELDOUT) {tr:.3f} train(sv) {sc:.3f} | vgain {vg:+.3f} rscale {rs:.3f} Ha {st[-1]['H_a']:.2f} v {vs} tau {taus} dBind {db} | {rec['tok_s']} tok/s peak {rec['peak_MiB']}MiB",flush=True)
    dt=time.time()-t0; fc=curve[-1] if curve else {}
    summ={"tag":TAG,"arch":"loop2","params_M":round(P/1e6,2),"dim":DIM,"in":IN,"core":CORE,"out":OUT,"T":T,"eff_depth":IN+CORE*T+OUT,
          "seq":SEQ,"batch":BATCH,"seen_tok":seen,"wall_s":round(dt,1),"tok_s":round(seen/dt),
          "peak_MiB":round(torch.cuda.max_memory_allocated()/2**20),"v_gain_final":round(model.bind.v_gain.item(),4),
          "role_scale_final":round(model.bind.role_scale.item(),4),
          "vasana_final":[round(x,4) for x in model.bind.vasana.tolist()],
          "final":fc,"curve":curve}
    with open(WORK+f"/train_{TAG}.json","w",encoding="utf-8") as f: json.dump(summ,f,indent=2)
    torch.save(model.state_dict(),WORK+f"/{TAG}_final.pt")
    print(f"[{TAG}] DONE {P/1e6:.1f}M eff-depth{IN+CORE*T+OUT} ce->{fc.get('ce')} ppl {fc.get('ppl')} | transfer(pron) {fc.get('pref_transfer_pron')} train(sv) {fc.get('pref_train_sv')} | {round(seen/dt)} tok/s peak {summ['peak_MiB']}MiB",flush=True)

if __name__=="__main__":
    main()
