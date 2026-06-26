import os,glob
for d in ["/content","/root",os.getcwd()]:
    hit=glob.glob(d+"/dp_rlhf_fairness_full.ipynb")
    print(d, "->", hit)
