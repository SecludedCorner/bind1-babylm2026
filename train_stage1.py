"""
Stage-1 (consistency-spine) trainer for BabyLM Strict-Small.
Standard ~25M causal decoder (RoPE + SwiGLU + RMSNorm, full causal attn via SDPA)
+ WELL-FORMEDNESS CONSISTENCY objective (BRIO-style LENGTH-NORMALIZED sequence-margin:
model must prefer the original over a structure-corrupted twin) mixed with next-token CE.

Honesty guard (the falsifiable core): TRAIN corruptions = {subject-verb agreement (c_sv),
determiner-number (c_det)}. HELD-OUT = pronoun-number (c_pron) -> used ONLY as the transfer test
("does a general prefer-well-formed signal generalize to a grammatical phenomenon never trained?").

Deliverable is a stock causal LM; the consistency loss is train-time only. All borrows
(BRIO length-norm margin, GPT-BERT-ish config) reimplemented from the papers, no code copied.

Usage: python train_stage1.py [DIM] [NLAYER] [NHEAD] [SEQ] [BATCH] [CONS_BATCH] [TARGET_CE_TOK] [LAMBDA] [OUT_TAG]
"""
import os, sys, glob, time, math, json, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer

# Paths are script-relative (repo layout: babylm/pilot-4060/<this>, babylm/corpus-2026-strict-small, babylm/alaya-strict-small).
# Override with env vars BABYLM_ROOT / BABYLM_CORPUS / BABYLM_WORK if your layout differs. No editing needed for the default repo.
_ROOT  = os.environ.get("BABYLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = os.environ.get("BABYLM_CORPUS", os.path.join(_ROOT, "corpus-2026-strict-small"))
WORK   = os.environ.get("BABYLM_WORK",   os.path.join(_ROOT, "alaya-strict-small"))
TOKJSON = os.path.join(WORK, "tokenizer.json")
TOKBIN  = os.path.join(WORK, "tokens_u16.bin")

# ---------- model ----------
def build_rope(T, D, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=device).float() / D))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)                 # (T, D/2)
    emb = torch.cat([f, f], dim=-1)         # (T, D)
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, cos, sin):                # x:(B,H,T,D)  cos/sin:(T,D)
    cos = cos[None, None]; sin = sin[None, None]
    return x * cos + rotate_half(x) * sin

class Attn(nn.Module):
    def __init__(self, d, nh):
        super().__init__(); self.nh = nh; self.hd = d // nh
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
    def forward(self, x, cos, sin):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin); k = apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(B, T, D))

class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False); self.w3 = nn.Linear(d, h, bias=False); self.w2 = nn.Linear(h, d, bias=False)
    def forward(self, x): return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, d, nh, h):
        super().__init__()
        self.n1 = nn.RMSNorm(d); self.attn = Attn(d, nh); self.n2 = nn.RMSNorm(d); self.mlp = SwiGLU(d, h)
    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin); return x + self.mlp(self.n2(x))

class LM(nn.Module):
    def __init__(self, vocab, d=384, nl=12, nh=6):
        super().__init__()
        h = ((int(8/3*d) + 63)//64)*64
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, nh, h) for _ in range(nl)])
        self.nf = nn.RMSNorm(d); self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight              # tied
        self.d = d; self.nh = nh
        # GPT-style init: small std everywhere + residual-projection downscaling by 1/sqrt(2*nl).
        # (Without this, nn.Embedding's default N(0,1) + tied head makes logits explode -> nonsense CE.)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o.weight, std=0.02/math.sqrt(2*nl))
            nn.init.normal_(blk.mlp.w2.weight, std=0.02/math.sqrt(2*nl))
        nn.init.normal_(self.emb.weight, std=0.02)      # also sets tied head weight
    def forward(self, ids):
        cos, sin = build_rope(ids.shape[1], self.d // self.nh, ids.device)
        h = self.emb(ids)
        for b in self.blocks: h = b(h, cos, sin)
        return self.head(self.nf(h))

# ---------- corruption miner (parser-free, word-level) ----------
# ELECTRA lesson (our own borrow-ledger): PLAUSIBLE, grammaticality-breaking single-token edits
# give real signal; random-scramble/funcdrop are too easy (CE rejects them trivially -> null).
SV   = {"is":"are","are":"is","was":"were","were":"was","has":"have","have":"has","does":"do","do":"does"}  # subject-verb agreement
DET  = {"this":"these","these":"this","that":"those","those":"that"}                                        # determiner-number
PRON = {"he":"they","she":"they","they":"he","it":"they"}                                                    # pronoun-number (HELD OUT)

def _swap(w, table):
    idx = [i for i,x in enumerate(w) if x.lower() in table]
    if not idx: return None
    j = random.choice(idx); rep = table[w[j].lower()]
    nw = w[:]; nw[j] = rep.capitalize() if w[j][:1].isupper() else rep
    return nw if nw != w else None
def c_sv(w):   return _swap(w, SV)     # trained
def c_det(w):  return _swap(w, DET)    # trained
def c_pron(w): return _swap(w, PRON)   # HELD OUT (transfer test only)

TRAIN_CORRUPT = [c_sv, c_det]          # plausible, grammaticality-breaking

def make_pair(words, corruptors):
    random.shuffle(corruptors := corruptors[:])
    for c in corruptors:
        cw = c(words)
        if cw and cw != words: return words, cw
    return None

# ---------- data ----------
def load_lines():
    lines = []
    for f in sorted(glob.glob(CORPUS + "/*.train.txt")):
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                ws = ln.split()
                if 6 <= len(ws) <= 40: lines.append(ws)
    return lines

def enc_sent(tok, words, bos, eos):
    return [bos] + tok.encode(" ".join(words)).ids + [eos]

def pad_batch(lists, pad, device):
    L = max(len(x) for x in lists)
    ids = torch.full((len(lists), L), pad, dtype=torch.long)
    lens = torch.empty(len(lists), dtype=torch.long)
    for i,x in enumerate(lists):
        ids[i,:len(x)] = torch.tensor(x); lens[i] = len(x)
    return ids.to(device), lens.to(device)

def norm_seqlp(model, ids, lens, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(ids)
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok = lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)      # (B,T-1)
    T = ids.shape[1]
    m = (torch.arange(T-1, device=ids.device)[None,:] < (lens-1)[:,None]).float()
    return (tok*m).sum(1) / m.sum(1).clamp(min=1)                  # length-normalized

@torch.no_grad()
def pref_acc(model, pairs, tok, bos, eos, pad, device, amp):
    # fraction where norm_lp(original) > norm_lp(corrupt)
    o = [enc_sent(tok,a,bos,eos) for a,_ in pairs]; c = [enc_sent(tok,b,bos,eos) for _,b in pairs]
    oid,ol = pad_batch(o,pad,device); cid,cl = pad_batch(c,pad,device)
    return (norm_seqlp(model,oid,ol,amp) > norm_seqlp(model,cid,cl,amp)).float().mean().item()

def main():
    a = sys.argv
    DIM=int(a[1]) if len(a)>1 else 384; NL=int(a[2]) if len(a)>2 else 12; NH=int(a[3]) if len(a)>3 else 6
    SEQ=int(a[4]) if len(a)>4 else 256; BATCH=int(a[5]) if len(a)>5 else 16
    CB=int(a[6]) if len(a)>6 else 16; TARGET=int(a[7]) if len(a)>7 else 300000
    LAM=float(a[8]) if len(a)>8 else 1.0; TAG=a[9] if len(a)>9 else "s1_probe"
    CKPT_EVERY=int(a[10]) if len(a)>10 else 0   # tokens between intermediate checkpoints (competition rule: ~every 1M words)
    dev="cuda"; SEED=int(os.environ.get("BABYLM_SEED","0")); random.seed(SEED); torch.manual_seed(SEED)

    tok = Tokenizer.from_file(TOKJSON); V = tok.get_vocab_size()
    bos=tok.token_to_id("<bos>"); eos=tok.token_to_id("<eos>"); pad=tok.token_to_id("<pad>")
    assert os.path.exists(TOKBIN), f"{TOKBIN} missing -- run make_tokens.py first"
    toks = np.fromfile(TOKBIN, dtype=np.uint16).astype(np.int64); data = torch.from_numpy(toks)
    nblk = (len(toks)-1)//SEQ
    assert nblk > 0, f"tokens_u16.bin too small ({len(toks)} tokens) for SEQ={SEQ}"
    lines = load_lines()
    # build a fixed held-out agreement transfer set + a trained-type (scramble) control set
    random.shuffle(lines)
    transfer=[]; scr=[]   # transfer = HELD-OUT pronoun-number; scr = trained-type subject-verb control
    for w in lines:
        if len(transfer)<400:
            p=make_pair(w,[c_pron])
            if p: transfer.append(p); continue
        if len(scr)<400:
            p=make_pair(w,[c_sv])
            if p: scr.append(p)
        if len(transfer)>=400 and len(scr)>=400: break

    model = LM(V, DIM, NL, NH).to(dev).train()
    P = sum(p.numel() for p in model.parameters())
    print(f"LM d{DIM} L{NL} h{NH} vocab{V} params={P/1e6:.2f}M | CE seq{SEQ}xb{BATCH} cons b{CB} lambda{LAM}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9,0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(); t0=time.time()
    seen=0; step=0; curve=[]; next_ck=CKPT_EVERY
    while seen < TARGET:
        # CE on packed stream
        idx = torch.randint(0, nblk, (BATCH,), generator=g)
        x = torch.stack([data[i*SEQ:(i+1)*SEQ+1] for i in idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, V).float(), x[:, 1:].reshape(-1))
        # consistency margin (skipped when LAM==0 -> clean CE-only baseline = the competition entry)
        if LAM > 0:
            pairs = [p for p in (make_pair(random.choice(lines), TRAIN_CORRUPT) for _ in range(CB)) if p]
            o=[enc_sent(tok,a_,bos,eos) for a_,_ in pairs]; c=[enc_sent(tok,b_,bos,eos) for _,b_ in pairs]
            oid,ol=pad_batch(o,pad,dev); cid,cl=pad_batch(c,pad,dev)
            lp_o=norm_seqlp(model,oid,ol,True); lp_c=norm_seqlp(model,cid,cl,True)
            margin = F.relu(0.5 - (lp_o - lp_c)).mean(); loss = ce + LAM*margin
        else:
            margin = torch.zeros((), device=dev); loss = ce
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        step+=1; seen += BATCH*SEQ
        if CKPT_EVERY and seen >= next_ck:
            os.makedirs(WORK+"/ckpt", exist_ok=True)
            torch.save(model.state_dict(), WORK+f"/ckpt/{TAG}_{int(seen/1e6)}Mtok.pt")
            print(f"  [ckpt] {TAG}_{int(seen/1e6)}Mtok.pt", flush=True); next_ck += CKPT_EVERY
        if step==1 or step%20==0:
            model.eval()
            tr = pref_acc(model, transfer, tok, bos, eos, pad, dev, True)   # HELD-OUT agreement (transfer)
            sc = pref_acc(model, scr, tok, bos, eos, pad, dev, True)        # trained-type (scramble)
            model.train()
            pk=torch.cuda.max_memory_allocated()/2**20
            rec={"step":step,"tok":seen,"ce":round(ce.item(),4),"ppl":round(math.exp(min(ce.item(),20)),1),
                 "margin":round(margin.item(),4),"pref_transfer_pron":round(tr,3),"pref_train_sv":round(sc,3),
                 "tok_s":round(seen/(time.time()-t0)),"peak_MiB":round(pk)}
            curve.append(rec)
            print(f"[{TAG}] st{step:4d} {seen/1e6:5.2f}M ce {ce.item():.3f} ppl {rec['ppl']:7.1f} margin {margin.item():.3f} | prefAcc transfer(pron,HELDOUT) {tr:.3f}  train(sv) {sc:.3f} | {rec['tok_s']} tok/s peak {rec['peak_MiB']}MiB", flush=True)
    dt=time.time()-t0
    summ={"tag":TAG,"arch":"mono","params_M":round(P/1e6,2),"dim":DIM,"nlayer":NL,"nhead":NH,"vocab":V,"seq":SEQ,"batch":BATCH,
          "cons_batch":CB,"lambda":LAM,"seen_tok":seen,"wall_s":round(dt,1),"tok_s":round(seen/dt),
          "peak_MiB":round(torch.cuda.max_memory_allocated()/2**20),"final":curve[-1] if curve else None,"curve":curve}
    out=WORK+f"/train_{TAG}.json"
    with open(out,"w",encoding="utf-8") as f: json.dump(summ,f,indent=2)
    torch.save(model.state_dict(), WORK+f"/{TAG}_final.pt")
    fc=curve[-1] if curve else {}
    print(f"[{TAG}] DONE {P/1e6:.1f}M ce->{fc.get('ce')} ppl {fc.get('ppl')} | prefAcc transfer(pron,HELDOUT) {fc.get('pref_transfer_pron')} train(sv) {fc.get('pref_train_sv')} | {round(seen/dt)} tok/s peak {summ['peak_MiB']}MiB -> {out}", flush=True)

if __name__ == "__main__":
    main()
