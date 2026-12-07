"""merge a LoRA adapter into the base model -> <out>/merged (as the training scripts do).  usage: merge_adapter.py <adapter_dir> <out_dir>"""
import sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
BASE = Path(__import__("os").environ.get("BASE_MODEL", "Qwen/Qwen3-4B"))   # local directory of the base model
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, local_files_only=True)
m = PeftModel.from_pretrained(m, sys.argv[1]).merge_and_unload().to(torch.bfloat16)
out = Path(sys.argv[2]) / "merged"; m.save_pretrained(out); tok.save_pretrained(out); print("merged ->", out)
