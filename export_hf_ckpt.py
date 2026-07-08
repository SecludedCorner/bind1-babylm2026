"""Export ONE growth checkpoint .pt as a self-contained HF model dir (for leaderboard
chck_*M branches). Same logic as export_hf.py but takes an explicit .pt path + out dir,
reusing the parent run's train_<CONFIG_TAG>.json for the architecture config.

Usage: python export_hf_ckpt.py <CONFIG_TAG> <PT_PATH> <OUT_DIR>
  e.g. python export_hf_ckpt.py loop2_full ../alaya-strict-small/ckpt/loop2_full_1.6Mtok.pt /tmp/chck_1M
"""
import os, sys, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_babylm import BabyLMConfig, BabyLMForCausalLM
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer

_ROOT = os.environ.get("BABYLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK  = os.environ.get("BABYLM_WORK", os.path.join(_ROOT, "alaya-strict-small"))

def main():
    assert len(sys.argv) == 4, "usage: python export_hf_ckpt.py <CONFIG_TAG> <PT_PATH> <OUT_DIR>"
    tag, pt, out = sys.argv[1], sys.argv[2], sys.argv[3]
    jpath = os.path.join(WORK, f"train_{tag}.json")
    assert os.path.exists(jpath), f"{jpath} missing"
    assert os.path.exists(pt), f"{pt} missing"
    summ = json.load(open(jpath, encoding="utf-8"))
    vocab = Tokenizer.from_file(os.path.join(WORK, "tokenizer.json")).get_vocab_size()
    sd = torch.load(pt, map_location="cpu")
    arch = summ.get("arch") or ("loop" if "core" in summ else "mono")
    if arch in ("loop", "loop2"):
        cfg = BabyLMConfig(arch=arch, vocab_size=vocab, dim=summ["dim"],
                           in_n=summ["in"], core_n=summ["core"], out_n=summ["out"], T=summ["T"], K=16, nhead=6)
    else:
        cfg = BabyLMConfig(arch="mono", vocab_size=vocab, dim=summ["dim"],
                           n_layer=summ["nlayer"], nhead=summ["nhead"])
    cfg.auto_map = {"AutoConfig": "modeling_babylm.BabyLMConfig",
                    "AutoModel": "modeling_babylm.BabyLMModel",
                    "AutoModelForCausalLM": "modeling_babylm.BabyLMForCausalLM"}
    model = BabyLMForCausalLM(cfg)
    remapped = {("backbone." + k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    assert not unexpected, f"unexpected keys (model/ckpt mismatch): {unexpected[:6]}"
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=False)   # tied weights -> avoid safetensors shared-storage error
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeling_babylm.py"), out)
    tk = PreTrainedTokenizerFast(tokenizer_file=os.path.join(WORK, "tokenizer.json"),
                                 bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", pad_token="<pad>")
    tk.save_pretrained(out)
    # round-trip: reload via trust_remote_code and compare logits
    m2 = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True)
    x = torch.randint(1, vocab, (2, 16))
    model.eval(); m2.eval()
    with torch.no_grad():
        diff = (model(x).logits - m2(x).logits).abs().max().item()
    print(f"{os.path.basename(pt)} -> {out}  round-trip max|logit diff| = {diff:.2e}  {'OK' if diff < 1e-3 else 'MISMATCH!'}")
    assert diff < 1e-3, "round-trip mismatch"

if __name__ == "__main__":
    main()
