"""Fast diagnostic: what's preinstalled on the 2026 Colab image, and what forces a numpy downgrade."""
import importlib, sys
print("python:", sys.version.split()[0])
for m in ["numpy", "pandas", "pyarrow", "torch", "transformers", "datasets",
          "peft", "opacus", "accelerate", "sklearn"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:12s} NOT INSTALLED ({type(e).__name__})")

# does installing opacus/peft (unpinned) keep numpy 2.x?
import subprocess
print("\n[dry-run] resolving 'opacus peft' against the image ...", flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run",
                    "opacus", "peft"], capture_output=True, text=True)
print(r.stdout[-2500:])
print(r.stderr[-1500:])
