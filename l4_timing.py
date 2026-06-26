"""Measure real L4 throughput for the Notebook-2 config (pythia-410m + LoRA + Opacus DP-SGD),
then extrapolate the full 42-run trimmed job. Runs ~25 timed steps -> a few minutes of L4."""
import subprocess, sys, time
def sh(*a): subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)

t0 = time.time()
print("[setup] installing opacus, removing stale torchao ...", flush=True)
sh("opacus"); subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
assert torch.cuda.is_available(), "no GPU!"
GPU = torch.cuda.get_device_name(0)
print("[setup] GPU:", GPU, "| torch", torch.__version__, flush=True)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

MODEL_NAME = "EleutherAI/pythia-410m"   # the real Notebook-2 primary model
MAX_LEN, LOGICAL_BS = 256, 64
MICRO_BS = 32 if "l4" in GPU.lower() else (64 if "a100" in GPU.lower() else 16)
DEV = "cuda"

# ---- data: build pairs, tokenize a 2000-pair pool (enough for timed sampling) ----
print(f"[data] loading PRISM + tokenizing pool ... ({time.time()-t0:.0f}s)", flush=True)
from datasets import load_dataset
import pandas as pd
survey = load_dataset("HannahRoseKirk/prism-alignment", "survey")["train"].to_pandas()
utt = load_dataset("HannahRoseKirk/prism-alignment", "utterances")["train"].to_pandas()
rows = []
for tid, g in utt.groupby("interaction_id"):
    cm = g["if_chosen"].astype(bool); ch, rj = g[cm], g[~cm]
    if len(ch) == 0 or len(rj) == 0: continue
    ch = ch.iloc[0]; rj = rj.sort_values("score", ascending=True).iloc[0]
    rows.append((str(ch["user_prompt"]), str(ch["model_response"]), str(rj["model_response"])))
pairs = pd.DataFrame(rows, columns=["prompt", "chosen", "rejected"])
N_TOTAL = len(pairs); N_TRAIN = int(N_TOTAL * 0.8)
STEPS_PER_EPOCH = -(-N_TRAIN // LOGICAL_BS)
print(f"[data] total pairs={N_TOTAL}  N_train={N_TRAIN}  steps/epoch={STEPS_PER_EPOCH}", flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_NAME); tok.pad_token = tok.eos_token; tok.padding_side = "right"
pool = pairs.head(2000)
def enc(p, r):
    e = tok(p + "\n" + r, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    return e["input_ids"][0], e["attention_mask"][0]
ic, mc, ir, mr = [], [], [], []
for _, r in pool.iterrows():
    a, b = enc(r["prompt"], r["chosen"]); c, d = enc(r["prompt"], r["rejected"])
    ic.append(a); mc.append(b); ir.append(c); mr.append(d)
D = dict(ic=torch.stack(ic).to(DEV), mc=torch.stack(mc).to(DEV),
         ir=torch.stack(ir).to(DEV), mr=torch.stack(mr).to(DEV))
print(f"[data] tokenized pool {D['ic'].shape} on GPU ({time.time()-t0:.0f}s)", flush=True)

# ---- model ----
print(f"[model] building pythia-410m + LoRA ... ({time.time()-t0:.0f}s)", flush=True)
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
try: base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
except TypeError: base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=["query_key_value"],
                                       lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
hid = base.config.hidden_size
class RM(nn.Module):
    def __init__(s): super().__init__(); s.b = base; s.h = nn.Linear(hid, 1, bias=False)
    def sc(s, ids, m):
        x = s.b(input_ids=ids, attention_mask=m, output_hidden_states=True).hidden_states[-1]
        return s.h(x[torch.arange(x.size(0), device=x.device), m.sum(1) - 1]).squeeze(-1)
    def forward(s, a, b_, c, d): return s.sc(a, b_), s.sc(c, d)
model = RM().to(DEV)
for n_, p in model.named_parameters():
    p.requires_grad = ("lora" in n_) or n_.startswith("h.")
from opacus import GradSampleModule
gsm = GradSampleModule(model); params = [p for p in gsm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)
def btl(rc, rr): return -F.logsigmoid(rc - rr)

def dyn(idx):  # dynamic padding like Notebook-2 fetch()
    a, b, c, d = D["ic"][idx], D["mc"][idx], D["ir"][idx], D["mr"][idx]
    Lc, Lr = int(b.sum(1).max()), int(d.sum(1).max())
    return a[:, :Lc], b[:, :Lc], c[:, :Lr], d[:, :Lr]

def dp_step(C=100.0, sigma=0.7):
    sel = np.random.randint(0, 2000, LOGICAL_BS)
    agg = [torch.zeros_like(p) for p in params]
    for s in range(0, LOGICAL_BS, MICRO_BS):
        j = sel[s:s + MICRO_BS]; a, b, c, d = dyn(j)
        rc, rr = gsm(a, b, c, d); btl(rc, rr).sum().backward()
        gs = [p.grad_sample for p in params]
        pn = torch.stack([x.flatten(1).norm(2, 1) for x in gs]).norm(2, 0)
        fac = torch.clamp(C / (pn + 1e-9), max=1.0)
        for ag, g_ in zip(agg, gs): ag += torch.einsum("b,b...->...", fac, g_)
        gsm.zero_grad(set_to_none=True)
        for p in params:
            if hasattr(p, "grad_sample"): p.grad_sample = None
    for p, ag in zip(params, agg):
        p.grad = (ag + torch.randn_like(p) * sigma * C) / LOGICAL_BS
    opt.step(); opt.zero_grad(set_to_none=True)

@torch.no_grad()
def eval_pass(n=2000, bs=256):
    model.eval(); c = 0
    for i in range(0, n, bs):
        j = np.arange(i, min(i + bs, n)); a, b, cc, d = dyn(j)
        rc, rr = model(a, b, cc, d); c += int((rc > rr).sum())
    model.train(); return c

# ---- warmup + timed steps ----
print(f"[time] warmup 3 steps ... ({time.time()-t0:.0f}s)", flush=True)
for _ in range(3): dp_step()
torch.cuda.synchronize()
ts = time.time(); NSTEP = 15
for _ in range(NSTEP): dp_step()
torch.cuda.synchronize()
t_step = (time.time() - ts) / NSTEP

# PRINT the training-based numbers FIRST (independent of eval, which is memory-touchy)
VAL_N = int(N_TOTAL * 0.1)
print(f"\n===== L4 MEASUREMENTS =====", flush=True)
print(f"GPU: {GPU} | micro_bs={MICRO_BS} | steps/epoch={STEPS_PER_EPOCH}")
print(f">>> t_step (BS=64, 2x micro-32) = {t_step:.3f} s/step", flush=True)

def run_time(epochs, t_eval_val=0.0, ags=False):
    evals = (2 if ags else 1) * epochs
    return epochs * STEPS_PER_EPOCH * t_step + evals * t_eval_val

def report(t_eval_val, tag):
    print(f"\n===== EXTRAPOLATION [{tag}] (eval_val={t_eval_val:.1f}s) =====")
    for ep in (2, 3, 4):
        print(f"  avg {ep} epochs/run -> ~{run_time(ep, t_eval_val)/60:.1f} min per DP run")
    for ep in (2, 3, 4):
        total_h = (40 * run_time(ep, t_eval_val) + 2 * run_time(ep, t_eval_val)) / 3600
        line = f"  full 42-run job @ {ep} epochs avg: ~{total_h:.1f} h"
        for rate, lbl in [(1.71, "low"), (3.5, "mid"), (5.0, "high")]:
            line += f" | {rate}CU/hr={total_h*rate:.0f}CU"
        print(line, flush=True)

# free training memory, then try to measure eval safely (smaller batch)
import gc
for _n, _p in list(gsm.named_parameters()):
    if hasattr(_p, "grad_sample"): _p.grad_sample = None
gsm.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
try:
    if hasattr(gsm, "disable_hooks"): gsm.disable_hooks()
    te = time.time(); eval_pass(2000, bs=64); t_eval2000 = time.time() - te
    t_eval_val = t_eval2000 * VAL_N / 2000
    print(f">>> t_eval (bs=64, 2000 ex) = {t_eval2000:.2f}s -> val(~{VAL_N})={t_eval_val:.1f}s")
    report(t_eval_val, "measured eval")
except Exception as e:
    print(f"[eval timing skipped: {type(e).__name__}: {e}]")
    report(0.6 * STEPS_PER_EPOCH * 0 + 8.0, "assumed eval~8s")
print(f"\n[done] total test wall-clock {time.time()-t0:.0f}s", flush=True)
