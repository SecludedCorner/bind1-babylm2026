"""Per-item oracle analysis of the entity-tracking T-sweep — CORRECT version (new-naming interface).

Supersedes tsweep_oracle.py: that proxy re-derived gold offline via
(cat, numops, example_id) joins, but prediction ids carry a per-UID sequential
counter (not example_id), so the join misaligned and could not reproduce the
official accuracies (29.95 != 41.68). This script instead reads per-item
`is_correct` recorded by the patched official eval itself
(evaluation_pipeline/sentence_zero_shot/compute_results.py, rank_and_evaluate),
whose aggregate numbers were verified to reproduce the official ones exactly
(bind1_tt3_s0: ti1 41.68 / ti2 41.57 / ti3 39.55 / ti4 36.54, macro).

Question: does inference-time iteration (T>1) EVER recover items that T=1 gets
wrong? Oracle = best-of-T per item = ceiling for ANY adaptive-T halting policy
(bind2) — PLUS a chance-null check (moved answers landing on gold at ~25% =
re-rolled noise, not recoverable signal). 2026-07-07 verdict on bind1_tt3_s0/s1/s2:
chance-null across all nine cells. Full account: experiments/ORACLE_bind2_null_result.md

Model resolution is meta-driven (works for any archived experiment, both naming
generations): experiments/<phase>/<ID>/meta.json must carry `hf_exports`
{"ti1": "<hf dir>", ...} (fill_meta.py auto-populates it). Prerequisite: run the
entity_tracking eval with --save_predictions (patched) for each ti variant.

Usage:
  python oracle_best_of_T.py <EXPERIMENT_ID> [--write]
  e.g. python oracle_best_of_T.py bind1_tt3_s0          # print analysis
       python oracle_best_of_T.py bind1_tt3_s1 --write  # also stamp metrics.oracle into meta.json
After --write, regenerate the viewer: python pilot-4060/build_index.py
"""
import os, sys, json, glob

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABYLM_ROOT", os.path.dirname(_HERE))
ARCH = os.path.join(ROOT, "experiments")
RES = os.path.join(ROOT, "babylm-eval", "strict", "results")
DOC = "ORACLE_bind2_null_result.md"

def die(msg):
    print(msg); sys.exit(1)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
write = "--write" in sys.argv
if not args: die(__doc__)
exp_id = args[0]

cand = glob.glob(os.path.join(ARCH, "*", exp_id, "meta.json"))
if not cand: die(f"no experiments/*/{exp_id}/meta.json (archive it first: save_experiment.py + fill_meta.py)")
mp = cand[0]
meta = json.load(open(mp, encoding="utf-8"))
hfx = meta.get("hf_exports") or {}
tis = sorted(int(k[2:]) for k in hfx if k.startswith("ti"))
if len(tis) < 2: die(f"{exp_id}: hf_exports has {len(tis)} ti variants ({hfx}) — need >=2 (run fill_meta.py / export variants)")

def load_items(model):
    p = os.path.join(RES, model, "main", "zero_shot", "causal",
                     "entity_tracking", "entity_tracking", "predictions.json")
    if not os.path.exists(p): return None, None
    dd = json.load(open(p, encoding="utf-8"))
    corr, pred = {}, {}
    for uid, blk in dd.items():
        for item in blk["predictions"]:
            if "is_correct" not in item: return None, None  # stale pre-patch predictions
            corr[item["id"]] = item["is_correct"]; pred[item["id"]] = item.get("pred_idx")
    return corr, pred

C, P = {}, {}
for T in tis:
    C[T], P[T] = load_items(hfx[f"ti{T}"])
    if C[T] is None:
        die(f"{exp_id} ti{T} ({hfx[f'ti{T}']}): predictions.json missing or pre-patch — rerun eval with --save_predictions")
base = min(tis)  # T=1 normally
ids = set(C[base])
for T in tis:
    if set(C[T]) != ids: die(f"id set mismatch at ti{T}")
N = len(ids)

acc = {T: 100 * sum(C[T][i] for i in ids) / N for T in tis}
oracle = 100 * sum(any(C[T][i] for T in tis) for i in ids) / N
o3 = [T for T in tis if T <= 3]
oracle3 = 100 * sum(any(C[T][i] for T in o3) for i in ids) / N
print(f"{exp_id}  N={N}  (ti variants: {tis}; physical: {[hfx[f'ti{t}'] for t in tis]})")
print("  acc    " + "  ".join(f"ti{T}={acc[T]:.2f}" for T in tis))
print(f"  ORACLE best-of-{{{','.join(map(str,o3))}}} = {oracle3:.2f}   (headroom over ti{base} = {oracle3-acc[base]:+.2f} pts)")
print(f"  ORACLE best-of-all  = {oracle:.2f}   (headroom over ti{base} = {oracle-acc[base]:+.2f} pts)")

# per-category / per-numops headroom
for label, keyf in (("category", lambda i: i.rsplit("_", 3)[0]), ("numops", lambda i: i.rsplit("_", 3)[1] + "_ops")):
    by = {}
    for i in ids:
        d = by.setdefault(keyf(i), [0, 0, 0])
        d[0] += 1; d[1] += C[base][i]; d[2] += any(C[T][i] for T in o3)
    print(f"  per-{label} (N / acc_ti{base} / oracle / headroom):")
    for k, (n, c1, co) in sorted(by.items()):
        print(f"    {k:15s} {n:5d}  {100*c1/n:6.2f}  {100*co/n:6.2f}  {100*(co-c1)/n:+6.2f}")

# noise-null check: moved wrong answers landing on gold at ~1/4 = re-rolled noise, not signal
print("  vs-base agreement and conditional recovery (uniform re-roll null = 25%):")
recovery = {}
for T in tis:
    if T == base: continue
    agree = sum(P[T][i] == P[base][i] for i in ids)
    moved = [i for i in ids if (not C[base][i]) and P[T][i] != P[base][i]]
    rec = sum(C[T][i] for i in moved)
    broke = sum(1 for i in ids if C[base][i] and P[T][i] != P[base][i])
    pct = 100 * rec / max(len(moved), 1); recovery[str(T)] = round(pct, 1)
    print(f"    ti{T}: agree {100*agree/N:5.1f}%  | base-wrong & moved: {len(moved):4d}, recovered {rec:4d} ({pct:5.1f}%)"
          f"  | base-right & moved(broke): {broke:4d}")

if write:
    import datetime
    verdict = "chance-null" if all(abs(v - 25.0) < 2.5 for v in recovery.values()) else "above-null?VERIFY"
    meta.setdefault("metrics", {})["oracle"] = {
        "bo123": round(oracle3, 2), "bo_all": round(oracle, 2),
        "headroom_bo123": round(oracle3 - acc[base], 2), "acc_t1_micro": round(acc[base], 2),
        "recovery_pct": recovery, "null_pct": 25.0, "verdict": verdict,
        "date": datetime.date.today().isoformat(),
        "note": f"micro-pooled over {N} items (entity/entity_by_T are macro); recovery = P(correct | ti{base} wrong & answer moved) vs 25% re-roll null",
        "doc": DOC}
    json.dump(meta, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  [write] metrics.oracle -> {os.path.relpath(mp, ROOT)}  (now run: python pilot-4060/build_index.py)")
