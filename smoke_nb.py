"""End-to-end QUICK smoke of the PATCHED dp_rlhf_fairness_full.ipynb on a GPU VM.
Executes every code cell in order, but: (1) forces QUICK_TEST=True, (2) neutralizes the
google.colab drive mount (so it can't hang headless) -> saves to a local dir instead.
Validates census -> non-private -> all 4 arms -> ablations -> analysis with the real code.

Also reports timing split into SETUP (install/data/tokenize/defs, one-time cold start) vs
COMPUTE (the actual training test: non-private + census + grid + ablations + analysis)."""
import json, os, time

NB = "dp_rlhf_fairness_full.ipynb"
nb = json.load(open(NB))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

# code-cell indices: 0=install 1=config 2=data 3=tokenize 4=model/eval defs |
#                    5=NP baseline 6=census 7=DP engine defs 8=GRID 9=analysis 10=ablations 11=abl-analysis
SETUP_LAST = 4            # cells 0..4 are one-time cold start
COMPUTE_FIRST = 5         # cells 5.. are the real training test

ns = {"__name__": "__main__"}
t0 = time.time()
cell_t = []
compute_t0 = None
for i, c in enumerate(code_cells):
    src = "".join(c["source"])
    src = src.replace("from google.colab import drive", "raise ImportError('smoke: skip drive')")
    src = src.replace("QUICK_TEST = False", "QUICK_TEST = True")
    if i == COMPUTE_FIRST:
        compute_t0 = time.time()
        print(f"\n@@@@@@@@@@ COMPUTE PHASE STARTS (t={compute_t0-t0:.0f}s) @@@@@@@@@@", flush=True)
    ts = time.time()
    print(f"\n########## exec code-cell {i}  (t={ts-t0:.0f}s) ##########", flush=True)
    try:
        exec(compile(src, f"cell_{i}", "exec"), ns)
    except Exception as e:
        import traceback
        print(f"!!!! CELL {i} FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise
    dt = time.time() - ts
    cell_t.append(dt)
    print(f"---- cell {i} took {dt:.1f}s", flush=True)

total = time.time() - t0
setup = sum(cell_t[:SETUP_LAST + 1])
compute = sum(cell_t[COMPUTE_FIRST:])
print(f"\n=====> SMOKE COMPLETE <=====")
print(f"SETUP (cold start, cells 0-{SETUP_LAST}): {setup:.0f}s")
print(f"COMPUTE (training test, cells {COMPUTE_FIRST}-{len(cell_t)-1}): {compute:.0f}s")
print(f"TOTAL: {total:.0f}s")
print("per-cell seconds:", [f"{i}:{t:.0f}" for i, t in enumerate(cell_t)])
sd = ns.get("CFG", {}).get("SAVE_DIR", "?")
print("SAVE_DIR:", sd)
if isinstance(sd, str) and os.path.isdir(sd):
    print("artifacts:", sorted(os.listdir(sd)))
