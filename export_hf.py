"""
Export a trained .pt (LoopLM entry or LM monolith) as a stock HF AutoModelForCausalLM directory
(trust_remote_code) for babylm-eval / the leaderboard. Reads the run's train_<tag>.json for config,
loads <tag>_final.pt, saves a self-contained model dir (copies modeling_babylm.py), and round-trips
(logits must match after save->load).

Usage: python export_hf.py <TAG> [OUT_DIR]      e.g.  python export_hf.py loop_full
"""
import os, sys, json, shutil, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_babylm import BabyLMConfig, BabyLMForCausalLM
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer

_ROOT = os.environ.get("BABYLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK  = os.environ.get("BABYLM_WORK", os.path.join(_ROOT, "alaya-strict-small"))

def main():
    assert len(sys.argv) >= 2, "usage: python export_hf.py <TAG> [OUT_DIR]"
    tag = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, "hf_" + tag)
    jpath = os.path.join(WORK, f"train_{tag}.json"); pt = os.path.join(WORK, f"{tag}_final.pt")
    assert os.path.exists(jpath), f"{jpath} missing"; assert os.path.exists(pt), f"{pt} missing"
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
    print(f"arch={arch}  load: missing={len(missing)} unexpected={len(unexpected)}")
    assert not unexpected, f"unexpected keys (model/ckpt mismatch): {unexpected[:6]}"
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=False)   # tied weights -> avoid safetensors shared-storage error
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeling_babylm.py"), out)
    # save the tokenizer into the model dir so AutoTokenizer/AutoProcessor(...) works for eval
    from transformers import PreTrainedTokenizerFast
    tk = PreTrainedTokenizerFast(tokenizer_file=os.path.join(WORK, "tokenizer.json"),
                                 bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", pad_token="<pad>")
    tk.save_pretrained(out)
    print("saved HF model dir (+ tokenizer) ->", out)
    # round-trip: reload via trust_remote_code and compare logits
    m2 = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True)
    x = torch.randint(1, vocab, (2, 16))
    model.eval(); m2.eval()
    with torch.no_grad():
        diff = (model(x).logits - m2(x).logits).abs().max().item()
    print(f"round-trip max|logit diff| = {diff:.2e}  ->  {'OK' if diff < 1e-3 else 'MISMATCH!'}")

if __name__ == "__main__":
    main()
