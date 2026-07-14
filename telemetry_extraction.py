"""Extract the named Bind2 audit schema without changing the reference model.

Smoke-test environment:
  Python 3.11.15; torch 2.12.1+cu126; transformers 5.13.0.

Example:
  python telemetry_extraction.py ANON_MODEL_DIR --text "The child opened the book." --local-files-only --output telemetry.pt

Anonymous R2 modeling reference SHA-256:
  0397EF21449A697CC42D8B173801C184C96B7855CAF7F78958E032EFF58315A9

Code-line manifest for modeling_babylm.py:
  - Bind2 definition and outputs: lines 87-102 (`a`, `lab`, `tau`).
  - Stable call site: line 119 (`z, a, tau = self.bind(h, v)`).
  - Feedback update: line 121 (`v = sigmoid(self.vhead(h2))`).

The forward hook reads Bind2's `(z, a, tau)` output and its `v_prev` input.
The default Hugging Face forward output does not emit these tensors. This
script supplies a named, code-located extraction path and saves telemetry only;
it computes no benchmark score or paper result. Inputs are restricted to one
unpadded sequence because the causal-LM wrapper does not pass attention masks
into its backbone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SCHEMA = {
    "assignment_distribution": {
        "source": "Bind2.forward output `a`",
        "shape": "[pass, batch, token, code]",
    },
    "assignment_entropy": {
        "source": "-sum_k a_k log(a_k), derived from `a`",
        "shape": "[pass, batch, token]",
    },
    "write_strength": {
        "source": "Bind2.forward output `tau`",
        "shape": "[pass, batch, token]",
    },
    "write_strength_stats": {
        "source": "mean/std/min/max over batch and token dimensions of `tau`",
        "shape": "[pass, 4]",
        "columns": ["mean", "std", "min", "max"],
    },
    "feedback": {
        "source": "Bind2.forward input `v_prev`; pass 1 uses the 0.5 sentinel",
        "shape": "[pass, batch, token]",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_path",
        help="Local Hugging Face export directory or model identifier.",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="Text to tokenize and run once.")
    inputs.add_argument(
        "--input-ids-json",
        type=Path,
        help="JSON list, nested list, or object with input_ids/attention_mask.",
    )
    parser.add_argument("--output", type=Path, default=Path("bind2_telemetry.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not contact the Hugging Face Hub.",
    )
    return parser.parse_args()


def load_inputs(args: argparse.Namespace) -> dict[str, torch.Tensor]:
    if args.text is not None:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            local_files_only=args.local_files_only,
        )
        encoded = tokenizer(
            args.text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
        )
        tensors = {
            key: value
            for key, value in encoded.items()
            if key in {"input_ids", "attention_mask"}
        }
        return validate_single_unpadded(tensors)

    payload: Any = json.loads(args.input_ids_json.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        input_ids = payload["input_ids"]
        attention_mask = payload.get("attention_mask")
    else:
        input_ids = payload
        attention_mask = None

    ids = torch.tensor(input_ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2:
        raise ValueError("input_ids must have shape [token] or [batch, token]")

    mask = torch.ones_like(ids)
    if attention_mask is not None:
        mask = torch.tensor(attention_mask, dtype=torch.long)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids")
    return validate_single_unpadded({"input_ids": ids, "attention_mask": mask})


def validate_single_unpadded(
    inputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError(
            "Telemetry extraction requires batch=1 with a single unpadded sequence."
        )
    mask = inputs.get("attention_mask")
    if mask is not None and not bool(torch.all(mask == 1)):
        raise ValueError(
            "Padded telemetry is rejected: this causal-LM wrapper does not pass "
            "attention_mask into the backbone, so padded telemetry is not trustworthy."
        )
    return inputs


def find_bind2(model: torch.nn.Module) -> tuple[str, torch.nn.Module]:
    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if module.__class__.__name__ == "Bind2"
    ]
    if len(candidates) != 1:
        names = [name for name, _ in candidates]
        raise RuntimeError(f"Expected exactly one Bind2 module; found {names}")
    return candidates[0]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    module_name, bind2 = find_bind2(model)
    captures: list[dict[str, torch.Tensor]] = []

    def capture(
        _module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        if len(inputs) < 2 or not isinstance(output, tuple) or len(output) != 3:
            raise RuntimeError("Unexpected Bind2 input/output schema")
        _, assignment, tau = output
        feedback = inputs[1]
        safe_assignment = assignment.float().clamp_min(torch.finfo(torch.float32).tiny)
        entropy = -(safe_assignment * safe_assignment.log()).sum(dim=-1)
        captures.append(
            {
                "assignment_distribution": assignment.detach().cpu(),
                "assignment_entropy": entropy.detach().cpu(),
                "write_strength": tau.detach().squeeze(-1).cpu(),
                "feedback": feedback.detach().squeeze(-1).cpu(),
            }
        )

    handle = bind2.register_forward_hook(capture)
    try:
        inputs = {key: value.to(device) for key, value in load_inputs(args).items()}
        with torch.inference_mode():
            model(**inputs)
    finally:
        handle.remove()

    if not captures:
        raise RuntimeError("Bind2 hook did not fire; verify that the export uses arch=loop2")

    assignment = torch.stack([item["assignment_distribution"] for item in captures])
    entropy = torch.stack([item["assignment_entropy"] for item in captures])
    write_strength = torch.stack([item["write_strength"] for item in captures])
    feedback = torch.stack([item["feedback"] for item in captures])
    reduce_dims = tuple(range(1, write_strength.ndim))
    stats = torch.stack(
        [
            write_strength.mean(dim=reduce_dims),
            write_strength.std(dim=reduce_dims, unbiased=False),
            write_strength.amin(dim=reduce_dims),
            write_strength.amax(dim=reduce_dims),
        ],
        dim=-1,
    )

    artifact = {
        "schema_version": 1,
        "module_name": module_name,
        "line_manifest": {
            "reference_file": "modeling_babylm.py",
            "bind2": "87-102",
            "call_site": "119",
            "feedback_update": "121",
        },
        "schema": SCHEMA,
        "assignment_distribution": assignment,
        "assignment_entropy": entropy,
        "write_strength": write_strength,
        "write_strength_stats": stats,
        "feedback": feedback,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(
        f"Wrote {args.output.resolve()} from {module_name}: "
        f"passes={assignment.shape[0]}, batch={assignment.shape[1]}, "
        f"tokens={assignment.shape[2]}; no benchmark metrics computed."
    )


if __name__ == "__main__":
    main()
