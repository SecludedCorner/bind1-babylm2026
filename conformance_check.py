"""Static G0 conformance check for the anonymous submission.

G0 (governed mutation) holds iff the direct-writer set into the bound state B
equals the declared commit-operator set W. This script performs that check by
structural inspection of the shipped modeling artifact; it runs no forward pass,
loads no evaluation data, and reports no benchmark metric.

Bound state B: the reserved last ``d_r`` residual dimensions rewritten by the
named re-stamp operator.

Declared commit-operator set W: the ``Bind2`` re-stamp module(s).

Direct writers into B are extracted structurally. In this architecture each
standard block adds two full-dimension residual terms with no slice mask
(``x = x + attn(...)`` then ``x = x + mlp(...)``), so every attention output
projection and every MLP output projection writes all ``d`` dimensions,
including the reserved slice. Those modules are therefore direct writers into B.

Code-line manifest for modeling_babylm.py:
  - Attn output projection ``o`` (Linear d -> d):            class Attn.
  - SwiGLU output projection ``w2`` (Linear h -> d):          class SwiGLU.
  - Unmasked residual additions of both:                      Block.forward.
  - Declared re-stamp of the last d_r dimensions:             class Bind2.

Conformance verdict: PASS iff the extracted direct-writer set is a subset of W.
For this artifact the core blocks write B after each re-stamp, so the extracted
set strictly contains W and G0 FAILS. Initializer modules (embedding and input
blocks that populate B before the first re-stamp) are reported separately; the
decisive failure is post-re-stamp writing by the shared core.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


RESIDUAL_WRITER_CLASSES = ("Attn", "SwiGLU")   # each lands on the full residual via Block.forward
COMMIT_OPERATOR_CLASS = "Bind2"                # the declared re-stamp of the reserved slice


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="Local anonymous model directory or identifier.")
    parser.add_argument("--d-model", type=int, default=384, help="Residual width d.")
    parser.add_argument("--d-reserved", type=int, default=64, help="Reserved slice width d_r.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--emit-manifest", type=Path, default=None,
                        help="Optional path to write the writer manifest as Markdown.")
    return parser.parse_args()


def output_features(module: torch.nn.Module) -> int | None:
    """Return the out_features of a residual-landing writer's output projection."""
    proj = getattr(module, "o", None) or getattr(module, "w2", None)
    return getattr(proj, "out_features", None) if proj is not None else None


def check(model: torch.nn.Module, d_model: int, d_reserved: int) -> dict:
    declared_W, residual_writers, initializers = [], [], []
    for name, module in model.named_modules():
        cls = module.__class__.__name__
        if cls == COMMIT_OPERATOR_CLASS:
            declared_W.append(name)
        elif cls in RESIDUAL_WRITER_CLASSES:
            of = output_features(module)
            if of == d_model:                       # output projection covers all d dims incl. reserved
                target = initializers if ".inp." in name or name.startswith("inp") else residual_writers
                target.append(name)
    extracted = set(declared_W) | set(residual_writers)
    undeclared = sorted(extracted - set(declared_W))
    verdict = "PASS" if extracted <= set(declared_W) else "FAIL"
    return {
        "d_model": d_model,
        "d_reserved": d_reserved,
        "declared_W": sorted(declared_W),
        "residual_writers": sorted(residual_writers),
        "initializers": sorted(initializers),
        "undeclared_direct_writers": undeclared,
        "verdict": verdict,
    }


def render_manifest(r: dict) -> str:
    lines = [
        "# Direct-writer manifest and G0 conformance verdict",
        "",
        f"- Bound state B: last {r['d_reserved']} of {r['d_model']} residual dimensions.",
        f"- Declared commit operators W ({len(r['declared_W'])}): {', '.join(r['declared_W']) or '(none)'}",
        f"- Extracted post-re-stamp direct writers into B ({len(r['residual_writers'])}): "
        f"{', '.join(r['residual_writers'][:6])}"
        + (" ..." if len(r['residual_writers']) > 6 else ""),
        f"- Initializers populating B before the first re-stamp ({len(r['initializers'])}): "
        f"{', '.join(r['initializers'][:6])}"
        + (" ..." if len(r['initializers']) > 6 else ""),
        f"- Undeclared direct writers (extracted \\ W): {len(r['undeclared_direct_writers'])}",
        "",
        f"**G0 conformance: {r['verdict']}** "
        + ("(extracted writer set == W)" if r["verdict"] == "PASS"
           else "(extracted writer set strictly contains W: the shared core writes B after each re-stamp)"),
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=args.local_files_only,
    )
    model.eval()
    result = check(model, args.d_model, args.d_reserved)
    manifest = render_manifest(result)
    print(manifest)
    if args.emit_manifest is not None:
        args.emit_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.emit_manifest.write_text(manifest + "\n", encoding="utf-8")
        print(f"\nWrote manifest to {args.emit_manifest.resolve()}")
    raise SystemExit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
