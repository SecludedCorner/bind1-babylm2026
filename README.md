# bind1 — a binding-loop language model (BabyLM 2026 Strict-Small)

Training, modeling, export, and analysis code for **bind1**, our BabyLM 2026 Strict-Small
entry: a 24M-parameter causal LM built as an iterative **binding loop**, trained from scratch
on the official 10M-word corpus on a single 8 GB consumer GPU (~2h).

**The three things this project is about:**

1. **Architecture** — a *microkernel*-shaped recurrent loop: labeling (bind a soft, revisable
   logic-role to each term, written into a dedicated 64-dim role slice — re-stamped each
   iteration, never accumulated), a weight-tied inference core, a per-position consistency
   verdict, and a trust-update edge where the *next* iteration's binding **trust** is fed that
   verdict through a learned gain plus per-role experience priors. World knowledge is
   deliberately out of scope (offloaded to retrieval; never used in training or evaluation).
   Every pathway is instrumented.
   **That is the design. The artifact holds the `R` grade only**, and the paper reports the
   gaps rather than the intent: dense transformer paths also write the reserved slice, so
   `conformance_check.py` returns **G0 FAIL**; the full residual crosses passes (**rho = 1**);
   no service adapter exists (**S** unmet); the scalar feedback edge is **causally inert at
   inference**; and functional privilege of the reserved slice is **UNVERIFIED**.
2. **Iteration** — what looping actually buys, measured honestly in both phases. *Training-time*
   iteration is where the binding capability forms; at *inference* the capability is harvestable
   in a single pass — grammar lives partly in the iterations (+3.2–4.5 BLiMP, 4/4 seeds),
   entity tracking lives in the write (and added iterations erode it where the write is healthy,
   yet carry an above-chance recovery in the one seed whose write collapsed — a recovery that, as of
   2026-07-09, does **not** survive the leaderboard's revised nothing-removed standard, so we retire the
   backup-pathway reading and keep the protocol).
   `oracle_best_of_T.py` implements the **chance-null protocol** that separates real recovery
   from re-rolled noise — our own +8-point "oracle headroom" died by this test.
3. **Binding** — the part with no found precedent (after an adversarial prior-art search):
   the *wiring* by which a learned consistency verdict at iteration $t$ is routed into the
   binding-write trust at iteration $t{+}1$, shaped by nothing but next-token cross-entropy.
   **The claim is about the specification, not a demonstrated effect**: in this artifact that
   scalar edge is **causally inert at inference**, and the paper reports it as such.
   The write primitive itself is the classic NTM/delta-rule overwrite, and the binding
   lineage (TPR, TP-Transformer, SysBinder, Slot Attention) is cited in the paper — the
   claim is a wiring, not a mechanism class.

## Artifacts

| What | Where |
|---|---|
| Entry model + 4-seed family + 18 growth checkpoints | [HF: bind1-babylm2026-strict-small](https://huggingface.co/SecludedCorner/bind1-babylm2026-strict-small) |
| Full per-item evaluation artifacts (all ablation families) | [HF dataset: bind1-babylm2026-eval-artifacts](https://huggingface.co/datasets/SecludedCorner/bind1-babylm2026-eval-artifacts) |
| Paper | *A Microkernel Language Model: Design Principles and a Recurrent Binding Precursor* — preprint, DOI [10.5281/zenodo.22141825](https://doi.org/10.5281/zenodo.22141825). Submitted to the BabyLM Challenge 2026 (Strict-Small track); **not accepted** |

## Repo layout

| File | Role |
|---|---|
| `train_loop.py` | trains the binding loop (arch `loop2`); positional args: `dim in core out T seq batch tokens tag ckpt_every`; env: `BABYLM_SEED`, `BABYLM_FREEZE_VGAIN` |
| `train_stage1.py` | trains the size-matched plain-decoder monolith control |
| `modeling_babylm.py` | self-contained HF `trust_remote_code` implementation (ships with the model) |
| `export_hf.py` / `export_hf_ckpt.py` | export a run / a growth checkpoint as a stock `AutoModelForCausalLM` dir (round-trip logit check) |
| `make_t_variant.py` / `make_ablation_variants.py` | forced-T inference variants; sever/T1 eval-time ablations |
| `oracle_best_of_T.py` | best-of-T oracle **with the chance-null recovery test** |
| `audit_gate_bypass.py` | audits any exported dir: is the loop live, or silently bypassed? (this audit caught our first variant's collapse) |
| `conformance_check.py` | static G0 check: extracts the direct-writer set into the reserved 64-dim slice and compares it to the declared commit operator. This model is an R-grade precursor and **fails G0** — the shared core writes the slice after each re-stamp (reports `W`, the undeclared writers, and the verdict) |
| `telemetry_extraction.py` | attaches a forward hook to the `Bind2` re-stamp and writes the assignment / trust / feedback telemetry schema for one unpadded sequence (no metrics, no forward-pass scores) |
| `patches/` | additive patch to the official `babylm-eval` pipeline recording per-item `pred_idx`/`gold_idx`/`is_correct` (scoring untouched; official aggregates reproduce exactly) |

## Quickstart

```bash
# env: python 3.11, torch >= 2.x (cuda), transformers, tokenizers
# corpus: official BabyLM 2026 strict-small (10M words); build a 16k BPE tokenizer on it

set BABYLM_SEED=0
python train_loop.py 384 3 4 3 3 256 16 150000000 loop2_full 16000000   # the entry (T=3), ~2h on an 8GB GPU
python train_stage1.py 384 12 6 256 16 24 150000000 0.0 baseline_full 16000000   # the monolith control

python export_hf.py loop2_full          # -> hf_loop2_full/ (stock AutoModelForCausalLM, trust_remote_code)
python audit_gate_bypass.py hf_loop2_full   # verify the loop is live (not bypassed)

# evaluation: official pipeline (github.com/babylm-org/babylm-eval), zero-shot backend `causal`;
# apply patches/*.diff first if you want per-item correctness for the chance-null analysis
```

Paths are `BABYLM_ROOT`/`BABYLM_WORK` env-overridable; scripts are repo-relative by default.

## Honest notes

Replicated over four random seeds with paired statistics; the seed variance is large, one
seed's write collapsed, and two of our pre-registered predictions failed informatively — all
reported, in the paper and in the model card, alongside the wins. Scope: 24M params, one
benchmark family, one architecture. We characterize; we do not claim a general verdict.

The headline paired comparison is **not** a win: against a 27M plain-decoder monolith the gain
is **+0.9 +/- 1.0 points and compute-confounded**. What this repo demonstrates is a trainable
composition and an audit discipline, not an advantage over the control.

## License / Citation

MIT. Yulin Yang (ORCID 0009-0007-4827-8449). *A Microkernel Language Model: Design Principles
and a Recurrent Binding Precursor.* Preprint, 2026.
DOI: [10.5281/zenodo.22141825](https://doi.org/10.5281/zenodo.22141825).
Submitted to the BabyLM Challenge 2026 (Strict-Small track); not accepted.
