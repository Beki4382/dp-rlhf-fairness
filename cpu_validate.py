"""CPU-only validation of the Notebook 2 pipeline (data -> pairs -> tokenize -> model -> one DP step).
Runs on a CPU Colab VM (~0 compute units). Uses pythia-160m for speed; same GPTNeoX arch as 410m.
Goal: catch column-name / dataset / LoRA / Opacus errors cheaply AND report the real PRISM pair count.
"""
import subprocess, sys, time, json

def sh(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

t0 = time.time()
print("[1/7] installing opacus; removing stale torchao that breaks peft LoRA injection ...", flush=True)
sh("opacus")
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)

import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
print("    torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)

MODEL_NAME = "EleutherAI/pythia-160m"   # arch-identical to 410m; small for CPU
MAX_LEN, GROUP_COL = 256, "region"

# ---------------- data prep (mirror of Notebook 2, Cell 3) ----------------
print(f"[2/7] loading PRISM ... ({time.time()-t0:.0f}s)", flush=True)
from datasets import load_dataset
import pandas as pd
survey = load_dataset("HannahRoseKirk/prism-alignment", "survey")["train"].to_pandas()
utt    = load_dataset("HannahRoseKirk/prism-alignment", "utterances")["train"].to_pandas()
print("    survey cols:", list(survey.columns))
print("    utterance cols:", list(utt.columns))

UID, TURNID = "user_id", "interaction_id"
TEXT, SCORE, CHOSEN_FLAG, PROMPT = "model_response", "score", "if_chosen", "user_prompt"
GROUP_SOURCE = {"region": "study_locale", "gender": "gender"}[GROUP_COL]
print("    group source col:", GROUP_SOURCE, "| sample values:",
      list(pd.Series(survey[GROUP_SOURCE].dropna().unique())[:8]))

print(f"[3/7] building preference pairs over ALL utterances ... ({time.time()-t0:.0f}s)", flush=True)
tp = time.time()
rows = []
for tid, g in utt.groupby(TURNID):
    ch_mask = g[CHOSEN_FLAG].astype(bool)
    ch, rj = g[ch_mask], g[~ch_mask]
    if len(ch) == 0 or len(rj) == 0:
        continue
    ch = ch.iloc[0]
    rj = rj.sort_values(SCORE, ascending=True).iloc[0]
    rows.append(dict(user_id=ch[UID], prompt=str(ch[PROMPT]),
                     chosen=str(ch[TEXT]), rejected=str(rj[TEXT])))
pairs_df = pd.DataFrame(rows)
demo = survey[["user_id", GROUP_SOURCE]].rename(columns={GROUP_SOURCE: "group"})
pairs_df = pairs_df.merge(demo, on="user_id", how="inner").dropna(subset=["group"])
pairs_df["group"] = pairs_df["group"].astype(str)
print(f"    pair-build took {time.time()-tp:.1f}s")
print("    >>> TOTAL PAIRS:", len(pairs_df))
print("    >>> N_TRAIN (80%):", int(len(pairs_df) * 0.8))
vc = pairs_df["group"].value_counts()
print("    >>> group distribution:\n", vc.to_string())

GROUPS = sorted(pairs_df["group"].unique()); G = len(GROUPS)
G2I = {g: i for i, g in enumerate(GROUPS)}

# ---------------- tokenize a small subset ----------------
print(f"[4/7] tokenizing a 64-pair subset ... ({time.time()-t0:.0f}s)", flush=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_NAME); tok.pad_token = tok.eos_token; tok.padding_side = "right"
sub = pairs_df.head(64)
def enc(p, r):
    e = tok(p + "\n" + r, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    return e["input_ids"][0], e["attention_mask"][0]
ids_c, m_c, ids_r, m_r, grp = [], [], [], [], []
for _, row in sub.iterrows():
    a, b = enc(row["prompt"], row["chosen"]); c, d = enc(row["prompt"], row["rejected"])
    ids_c.append(a); m_c.append(b); ids_r.append(c); m_r.append(d); grp.append(G2I[row["group"]])
ids_c = torch.stack(ids_c); m_c = torch.stack(m_c); ids_r = torch.stack(ids_r); m_r = torch.stack(m_r)
grp = torch.tensor(grp)
print("    tokenized:", ids_c.shape)

# ---------------- build model (mirror of Cell 5) ----------------
print(f"[5/7] building LoRA reward model ... ({time.time()-t0:.0f}s)", flush=True)
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
try:                                   # transformers 5.x renamed torch_dtype -> dtype
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
except TypeError:
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
lcfg = LoraConfig(r=16, lora_alpha=32, target_modules=["query_key_value"],
                  lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
base = get_peft_model(base, lcfg)
hid = base.config.hidden_size
class RM(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = base; self.head = nn.Linear(hid, 1, bias=False)
    def score(self, ids, mask):
        h = self.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
        last = h[torch.arange(h.size(0)), mask.sum(1) - 1]
        return self.head(last).squeeze(-1)
    def forward(self, ic, mc, ir, mr):
        return self.score(ic, mc), self.score(ir, mr)
model = RM()
for n_, p in model.named_parameters():
    p.requires_grad = ("lora" in n_) or n_.startswith("head")
print("    trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

def bt_loss(rc, rr):
    return -F.logsigmoid(rc - rr)

# ---------------- one Opacus per-sample-grad DP step (mirror of Cell 8) ----------------
print(f"[6/7] one Opacus DP-SGD step on 8-pair micro-batch ... ({time.time()-t0:.0f}s)", flush=True)
from opacus import GradSampleModule
gsm = GradSampleModule(model)
params = [p for p in gsm.parameters() if p.requires_grad]
MB, C, sigma = 8, 1.0, 1.0
ts = time.time()
rc, rr = gsm(ids_c[:MB], m_c[:MB], ids_r[:MB], m_r[:MB])
bt_loss(rc, rr).sum().backward()
gs = [p.grad_sample for p in params]
pn = torch.stack([x.flatten(1).norm(2, 1) for x in gs]).norm(2, 0)
factor = torch.clamp(C / (pn + 1e-9), max=1.0)
agg = [torch.einsum("b,b...->...", factor, g_) for g_ in gs]
for p, a_ in zip(params, agg):
    p.grad = (a_ + torch.randn_like(p) * sigma * C) / MB
print("    per-sample grad norms (first 8):", [round(float(x), 3) for x in pn.tolist()])
print(f"    one micro-batch fwd+bwd+clip on CPU took {time.time()-ts:.2f}s "
      f"(GPU will be far faster)")

# ---------------- privacy accountant sanity (mirror of Cell 8) ----------------
print(f"[7/7] Opacus RDP accountant sanity ... ({time.time()-t0:.0f}s)", flush=True)
from opacus.accountants.utils import get_noise_multiplier
N = int(len(pairs_df) * 0.8); B = 64
q = B / N; steps = (N // B + 1) * 4
for eps in (1.0, 2.0, 4.0, 8.0):
    s = get_noise_multiplier(target_epsilon=eps, target_delta=1.0 / (2 * N),
                             sample_rate=q, steps=steps, accountant="rdp")
    print(f"    eps={eps}: sigma={s:.3f}  (q={q:.4f}, steps={steps})")

print(f"\nALL CHECKS PASSED in {time.time()-t0:.0f}s. "
      f"pairs={len(pairs_df)} groups={G} -> steps/epoch~={N//B+1}")
