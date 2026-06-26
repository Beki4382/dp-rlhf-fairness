import os, subprocess
print("CWD=", os.getcwd())
print("HOME=", os.path.expanduser("~"))
print(subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip())
