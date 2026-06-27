"""Full (non-QUICK) run of the patched dp_rlhf_fairness_full.ipynb on a GPU VM.
- Neutralizes the google.colab drive mount (headless) -> saves to /content/dprlhf_out.
- Runs every code cell in order at the REAL config (QUICK_TEST stays False).
- Setup cells (0-4) must succeed. Compute cells (5-11) are retried up to 3x on error:
  the grid/ablation loops skip already-completed runs (results*.jsonl), so a retry resumes
  instead of restarting. This makes the ~4.4h job robust to transient OOM / hiccups.
Progress (per-run lines, per-cell timing) is printed with flush so it shows up in `colab log`.
"""
import json, os, time, traceback

NB = "dp_rlhf_fairness_full.ipynb"
nb = json.load(open(NB))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

SETUP_LAST = 4          # 0..4 = install/config/data/tokenize/defs (must succeed)
MAX_RETRY = 3           # compute cells: re-exec resumes via results*.jsonl

ns = {"__name__": "__main__"}
t0 = time.time()
cell_t = []

def run_cell(i, src):
    print(f"\n########## exec code-cell {i}  (t={time.time()-t0:.0f}s / {time.strftime('%H:%M:%S')}) ##########", flush=True)
    exec(compile(src, f"cell_{i}", "exec"), ns)

for i, c in enumerate(code_cells):
    src = "".join(c["source"])
    src = src.replace("from google.colab import drive", "raise ImportError('run: skip drive')")
    ts = time.time()
    attempts = 1 if i <= SETUP_LAST else MAX_RETRY
    for a in range(1, attempts + 1):
        try:
            run_cell(i, src)
            break
        except Exception as e:
            print(f"!!!! CELL {i} attempt {a}/{attempts} FAILED: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:
                pass
            if a == attempts:
                print(f"!!!! CELL {i} GIVING UP after {attempts} attempts", flush=True)
                raise
            print(f".... retrying cell {i} in 15s (completed runs will be skipped) ....", flush=True)
            time.sleep(15)
    dt = time.time() - ts
    cell_t.append(dt)
    print(f"---- cell {i} took {dt:.0f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

print(f"\n=====> FULL RUN COMPLETE in {time.time()-t0:.0f}s ({(time.time()-t0)/3600:.2f}h) <=====", flush=True)
print("per-cell seconds:", [f"{i}:{t:.0f}" for i, t in enumerate(cell_t)], flush=True)
sd = ns.get("CFG", {}).get("SAVE_DIR", "?")
print("SAVE_DIR:", sd, flush=True)
if isinstance(sd, str) and os.path.isdir(sd):
    print("artifacts:", sorted(os.listdir(sd)), flush=True)
    for f in ("results.jsonl", "results_ablation.jsonl"):
        p = os.path.join(sd, f)
        if os.path.exists(p):
            print(f"{f}: {sum(1 for _ in open(p))} runs recorded", flush=True)
