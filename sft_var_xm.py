"""SFT baseline: the student is trained with cross-entropy on the teacher's full solution, written as its thinking,
followed by the boxed final answer.   usage: sft_var.py <out_dir> --data sft.jsonl [--epochs 4] [--acc 4] [--lr 1e-4]
"""
import argparse, json, os, random, sys, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
GRPO = Path(__file__).resolve().parent / "common"   # shared prompt, grading and I/O helpers
sys.path.insert(0, str(GRPO))
import experiment as prior  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
BASE = Path(__import__("os").environ.get("BASE_MODEL", "Qwen/Qwen3-4B"))   # local directory of the base model
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--data", required=True); ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--base"); ap.add_argument("--acc", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
args = ap.parse_args()
if args.base: BASE = Path(args.base)
END = os.environ.get("END_TOKEN", "<|im_end|>")
out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
random.seed(0); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
data = []
for l in open(args.data):
    r = json.loads(l)
    ptxt = prior.format_prompt(tok, r["messages"], tokenize=False); OPEN = "" if ptxt.endswith("<think>\n") else "<think>\n"   # some templates open the thinking themselves
    p = tok(ptxt, add_special_tokens=False)["input_ids"]
    t = tok(OPEN + r["solution"].strip() + "\n</think>\n\nThe final answer is \\boxed{" + r["answer"] + "}." + END, add_special_tokens=False)["input_ids"]
    assert t[-1] == tok.convert_tokens_to_ids(END), (t[-3:], END)
    data.append((p, t))
print(len(data), "examples; longest target", max(len(t) for _, t in data), "tokens", flush=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, local_files_only=True).cuda()
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                       target_modules=os.environ.get("LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(",")))
for n, p in model.named_parameters():
    if p.requires_grad: p.data = p.data.float()
model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
log, t0, step = [], time.time(), 0
model.train()
for epoch in range(1, args.epochs + 1):
    order = list(range(len(data))); random.shuffle(order); tot, cnt = 0.0, 0
    opt.zero_grad()
    for j, i in enumerate(order, 1):
        p, t = data[i]
        x = torch.tensor([p + t]).cuda(); labels = x.clone(); labels[0, :len(p)] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=labels).loss
        (loss / args.acc).backward(); tot += loss.item() * len(t); cnt += len(t)
        if j % args.acc == 0 or j == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
    rec = {"epoch": epoch, "steps": step, "ce_per_token": tot / cnt, "elapsed": round(time.time() - t0)}
    log.append(rec); print(json.dumps(rec), flush=True); json.dump(log, open(out / "train_log.json", "w"), indent=1)
    model.save_pretrained(out / f"adapter_e{epoch}")
merged = model.merge_and_unload().to(torch.bfloat16)
merged.save_pretrained(out / "merged"); tok.save_pretrained(out / "merged")
print("saved merged model", flush=True)
