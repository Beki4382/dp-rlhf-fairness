import os
d="/content/dprlhf_out"
print("exists:", os.path.isdir(d))
for f in sorted(os.listdir(d)):
    p=os.path.join(d,f); print(f, os.path.getsize(p), "bytes")
rp=os.path.join(d,"results.jsonl")
if os.path.exists(rp): print("RESULTS LINES:", sum(1 for _ in open(rp)))
