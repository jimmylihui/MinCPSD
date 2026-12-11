"""One epoch of whole-chain on-policy self-distillation from pre-sampled student rollouts (resumable across epochs).

loss = token-mean KL(student || target) over every generated token of each rollout;
  default target      frozen base with the hint (guidance or full solution) in the user turn
  --calibrated        softmax(z_plain + z_hint - z_placebo) of the frozen base
usage: opsd_epoch.py <out_dir> --data stage1.jsonl --rollouts roll.jsonl --epoch E [--calibrated] [--acc 4] [--lr 1e-4]
Reads <out>/adapter_e{E-1} and <out>/opt.pt when E > 1; writes adapter_e{E}, opt.pt, merged/ (weights after epoch E), train_log.json.
"""
import argparse, json, os, random, sys, time
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, PeftModel, get_peft_model
GRPO = Path(__file__).resolve().parent / "common"   # shared prompt, grading and I/O helpers
sys.path.insert(0, str(GRPO))
import experiment as prior  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
HINT = ("\n\nHere are notes on a correct approach to this problem:\n----\n{hint}\n----\n"
        "Solve the problem yourself, as if for the first time: work through every step in full "
        "and check your computations. Write entirely in your own voice and do not refer to the "
        "notes or to any given solution.")
BASE = Path(__import__("os").environ.get("BASE_MODEL", "Qwen/Qwen3-4B"))   # local directory of the base model
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--data", required=True); ap.add_argument("--rollouts", required=True); ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--base", help="frozen self-teacher and starting weights (default: the base model)"); ap.add_argument("--token-clip", type=float, help="clamp each token KL to this maximum before the mean (OPSD: 0.05)"); ap.add_argument("--purified", action="store_true", help="Purified OPSD target: softmax(log p0 + c*tanh(centered(log pT - log pref)/c)), pref = the base model given the solution without the problem"); ap.add_argument("--pmi-c", type=float, default=10.0); ap.add_argument("--calibrated", action="store_true"); ap.add_argument("--acc", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
args = ap.parse_args()
if args.base: BASE = Path(args.base)
out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True); CHUNK = 1024; E = args.epoch
random.seed(E); torch.manual_seed(E)
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
END = tok.convert_tokens_to_ids(os.environ.get("END_TOKEN", "<|im_end|>")); ENDS = {END, tok.eos_token_id}; assert END is not None and END >= 0
rows = {}
for l in open(args.data):
    r = json.loads(l); pid, arm = r["id"].split("|"); rows.setdefault(pid, {})[arm] = r


def ids_of(d, hint=None):
    messages = [dict(m) for m in d["A"]["messages"]]
    if hint is not None:
        body, tail = messages[-1]["content"], prior.SOLVER_INSTRUCTION
        assert body.endswith(tail)
        messages[-1]["content"] = body[: -len(tail)] + HINT.format(hint=hint) + tail
    return tok(prior.format_prompt(tok, messages, tokenize=False), add_special_tokens=False)["input_ids"]


def ids_ref(d, hint):          # Purified OPSD reference probe: the solution in the note template, without the problem statement
    messages = [dict(m) for m in d["A"]["messages"]]
    messages[-1]["content"] = HINT.format(hint=hint).lstrip() + prior.SOLVER_INSTRUCTION
    return tok(prior.format_prompt(tok, messages, tokenize=False), add_special_tokens=False)["input_ids"]


data = []
for l in open(args.rollouts):
    r = json.loads(l); d = rows[r["id"]]; c = r["token_ids"]
    while c and c[-1] in ENDS: c = c[:-1]
    if r["finish_reason"] == "stop": c = c + [END]
    if os.environ.get("MAX_CHAIN"): c = c[:int(os.environ["MAX_CHAIN"])]   # gpt-oss: eager attention stores heads x T x T
    assert d["B"]["hint"] != d["C"]["hint"]
    data.append({"id": r["id"], "c": c, "plain": ids_of(d), "guided": ids_of(d, d["B"]["hint"]), "placebo": ids_ref(d, d["B"]["hint"]) if args.purified else ids_of(d, d["C"]["hint"])})
assert len(data) == len(rows), (len(data), len(rows))
assert not (args.purified and args.calibrated)
CAL = args.calibrated or args.purified
print(len(data), "rollouts | epoch", E, "| calibrated", args.calibrated, "| clip", args.token_clip, "| purified", args.purified, flush=True)

model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, local_files_only=True).cuda()
if E == 1:
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                           target_modules=os.environ.get("LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(",")))
else:
    model = PeftModel.from_pretrained(model, str(out / f"adapter_e{E-1}"), is_trainable=True)
for n, p in model.named_parameters():
    if p.requires_grad: p.data = p.data.float()
model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
if E > 1:
    opt.load_state_dict(torch.load(out / "opt.pt", map_location="cuda"))
backbone, head = model.base_model.model.model, model.base_model.model.lm_head


def hidden(ids, teacher):
    x = torch.tensor([ids]).cuda()
    if teacher:
        with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
            return backbone(input_ids=x).last_hidden_state[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return backbone(input_ids=x).last_hidden_state[0]


def chunk_kl(hs, ht, hp=None, hc=None):
    ls = head(hs).float().log_softmax(-1)
    with torch.no_grad():
        lt = head(ht).float().log_softmax(-1)
        if hp is not None and args.purified:
            d = lt - head(hc).float().log_softmax(-1); d = d - d.mean(-1, keepdim=True)
            lt = (head(hp).float().log_softmax(-1) + args.pmi_c * torch.tanh(d / args.pmi_c)).log_softmax(-1)
        elif hp is not None:
            lt = (lt + head(hp).float().log_softmax(-1) - head(hc).float().log_softmax(-1)).log_softmax(-1)
    kl = (ls.exp() * (ls - lt)).sum(-1)
    return kl if args.token_clip is None else kl.clamp(max=args.token_clip)


t0 = time.time(); order = list(range(len(data))); random.shuffle(order); ep_kl, ep_n, step = 0.0, 0, 0
model.train(); opt.zero_grad()
for j, i in enumerate(order, 1):
    ex = data[i]; c = ex["c"]
    ht = hidden(ex["guided"] + c, True)[len(ex["guided"]) - 1:-1]
    hp = hidden(ex["plain"] + c, True)[len(ex["plain"]) - 1:-1] if CAL else None
    hc = hidden(ex["placebo"] + c, True)[len(ex["placebo"]) - 1:-1] if CAL else None
    hs = hidden(ex["plain"] + c, False)[len(ex["plain"]) - 1:-1]
    Z = lambda h, k: None if h is None else h[k:k + CHUNK]
    kl = torch.cat([checkpoint(chunk_kl, hs[k:k + CHUNK], ht[k:k + CHUNK], Z(hp, k), Z(hc, k), use_reentrant=False) for k in range(0, len(c), CHUNK)])
    (kl.mean() / args.acc).backward()
    ep_kl += kl.sum().item(); ep_n += len(c)
    del ht, hs, hp, hc, kl
    if j % args.acc == 0 or j == len(order):
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
rec = {"epoch": E, "steps": step, "kl_per_token": ep_kl / ep_n, "mean_len": ep_n / len(data), "tokens": ep_n,
       "finished": sum(x["c"][-1] == END for x in data), "elapsed": round(time.time() - t0)}
print(json.dumps(rec), flush=True)
logp = out / "train_log.json"; log = json.load(open(logp)) if logp.exists() and E > 1 else []
log.append(rec); json.dump(log, open(logp, "w"), indent=1)
model.save_pretrained(out / f"adapter_e{E}"); torch.save(opt.state_dict(), out / "opt.pt")
merged = model.merge_and_unload().to(torch.bfloat16)
merged.save_pretrained(out / "merged"); tok.save_pretrained(out / "merged")
print("saved adapter and merged model", flush=True)
