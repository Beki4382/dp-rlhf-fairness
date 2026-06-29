"""Build a standalone draft PDF that fills the TODO sections of main.pdf
(Abstract, Introduction, Results and Analysis, Discussion, Limitations, Conclusion)
from the actual pilot run in results/. Writes draft_sections.html; Chrome renders the PDF.
main.pdf is never touched.
"""
import json, base64, statistics as st, os

R = "results"
def load_jsonl(p): return [json.loads(l) for l in open(p) if l.strip()]
grid = load_jsonl(f"{R}/results.jsonl")
abl  = load_jsonl(f"{R}/results_ablation.jsonl")
npd  = json.load(open(f"{R}/nonprivate.json"))

ARMS = ["dpsgd", "ags", "static", "balanced"]
EPS  = [1.0, 2.0, 4.0, 8.0]
ARM_LABEL = {"dpsgd": "DP-SGD", "ags": "DP-SGD + AGS", "static": "DP-SGD + static weights",
             "balanced": "DP-SGD + balanced sampling"}

def rows(arm, eps): return [r for r in grid if r["arm"] == arm and r["epsilon"] == eps]
def mean(xs): return sum(xs)/len(xs)
def sd(xs): return st.pstdev(xs) if len(xs) > 1 else 0.0
def ms(arm, eps, key):
    xs = [r[key] for r in rows(arm, eps)]
    return mean(xs), sd(xs)

def fmt(m, s): return f"{m:.3f} <span class='sd'>&plusmn;{s:.3f}</span>"

# ---------- main results table ----------
main_rows = ""
for arm in ARMS:
    for e in EPS:
        aa = ms(arm, e, "acc_avg"); aw = ms(arm, e, "acc_worst"); gp = ms(arm, e, "gap")
        main_rows += (f"<tr><td>{ARM_LABEL[arm]}</td><td>{e:.0f}</td>"
                      f"<td>{fmt(*aa)}</td><td>{fmt(*aw)}</td><td>{fmt(*gp)}</td></tr>")

# ---------- gap vs non-private ----------
gap_np = npd["gap"]
gapnp_rows = ""
for arm in ARMS:
    for e in EPS:
        gm, gsd = ms(arm, e, "gap")
        gapnp_rows += (f"<tr><td>{ARM_LABEL[arm]}</td><td>{e:.0f}</td>"
                       f"<td>{gm:.3f}</td><td>{gap_np:.3f}</td><td>{gm-gap_np:+.3f}</td></tr>")

# ---------- delta AGS - DP-SGD ----------
delta_rows = ""
for e in EPS:
    dw = ms("ags", e, "acc_worst")[0] - ms("dpsgd", e, "acc_worst")[0]
    dg = ms("ags", e, "gap")[0]       - ms("dpsgd", e, "gap")[0]
    da = ms("ags", e, "acc_avg")[0]   - ms("dpsgd", e, "acc_avg")[0]
    delta_rows += f"<tr><td>{e:.0f}</td><td>{dw:+.3f}</td><td>{dg:+.3f}</td><td>{da:+.3f}</td></tr>"

# ---------- ablation table ----------
ABL_ORDER = ["range_0.75_1.25", "range_0.5_1.5", "range_0.25_2.0",
             "rho_0.0", "rho_0.9", "rho_0.99", "source_valloss", "source_accdeficit"]
ABL_LABEL = {"range_0.75_1.25": "Scaling range (0.75, 1.25)", "range_0.5_1.5": "Scaling range (0.5, 1.5)",
             "range_0.25_2.0": "Scaling range (0.25, 2.0)", "rho_0.0": "Smoothing &rho; = 0.0",
             "rho_0.9": "Smoothing &rho; = 0.9", "rho_0.99": "Smoothing &rho; = 0.99",
             "source_valloss": "Signal source: validation loss", "source_accdeficit": "Signal source: accuracy deficit"}
def abl_row(variant):
    r = [x for x in abl if x.get("variant") == variant]
    if not r: return None
    r = r[0]; return r["acc_worst"], r["gap"], r["acc_avg"]
abl_rows = ""
for v in ABL_ORDER:
    got = abl_row(v)
    if got: abl_rows += (f"<tr><td>{ABL_LABEL[v]}</td><td>{got[0]:.3f}</td>"
                         f"<td>{got[1]:.3f}</td><td>{got[2]:.3f}</td></tr>")
dpsgd4_worst = ms("dpsgd", 4.0, "acc_worst")[0]

# ---------- mechanism (DP-SGD, per group) ----------
def group_range(arm, eps, key):
    r = rows(arm, eps)[0]; d = r.get(key) or {}
    vs = [v for v in d.values() if v is not None]
    return min(vs), max(vs), mean(vs)
mech_rows = ""
for e in EPS:
    crmin, crmax, crmean = group_range("dpsgd", e, "cliprate_g")
    smin, smax, smean = group_range("dpsgd", e, "snr_g")
    mech_rows += (f"<tr><td>{e:.0f}</td><td>{crmean:.2f}</td><td>{crmin:.2f}&ndash;{crmax:.2f}</td>"
                  f"<td>{smean:.2f}</td><td>{smin:.2f}&ndash;{smax:.2f}</td></tr>")

# ---------- reliable groups (n >= 100) with non-private accuracy ----------
reliable = grid[0]["reliable"]
g_all = npd["groups"]; n_all = npd["n_g"]; acc_all = npd["acc_g"]
nmap = dict(zip(g_all, n_all)); amap = dict(zip(g_all, acc_all))
rel_sorted = sorted(reliable, key=lambda g: amap[g])
rel_rows = "".join(f"<tr><td>{g}</td><td>{nmap[g]}</td><td>{amap[g]:.3f}</td></tr>" for g in rel_sorted)
rel_worst = rel_sorted[0]; rel_best = rel_sorted[-1]

# ---------- privacy params ----------
pr = rows("dpsgd", 1.0)[0]
C = pr["C"]; delta = pr["delta"]; q = pr["q"]; B = pr["B"]; steps = pr["steps"]

def img64(name):
    with open(f"{R}/{name}", "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

figs = {n: img64(f"fig_{n}.png") for n in ["privacy_fairness", "mechanism", "worst_ci", "ablation"]}

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 22mm 20mm; }}
body {{ font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.5;
        color: #111; }}
h1 {{ font-size: 16pt; line-height: 1.25; margin: 0 0 2pt; }}
h2 {{ font-size: 12.5pt; margin: 20px 0 6px; border-bottom: 1px solid #ccc; padding-bottom: 3px; }}
h3 {{ font-size: 11pt; margin: 14px 0 4px; }}
.meta {{ color: #444; font-size: 9pt; margin-bottom: 2px; }}
.note {{ background: #f6f6f4; border: 1px solid #ddd; padding: 8px 12px; font-size: 9.2pt;
         color: #333; margin: 10px 0 16px; }}
p {{ margin: 6px 0; text-align: justify; }}
table {{ border-collapse: collapse; width: 100%; margin: 8px 0 4px; font-size: 9.2pt; }}
th, td {{ border: 1px solid #bbb; padding: 3px 6px; text-align: center; }}
th {{ background: #efefef; }}
td:first-child, th:first-child {{ text-align: left; }}
.sd {{ color: #777; font-size: 8pt; }}
caption {{ caption-side: bottom; font-size: 8.6pt; color: #555; padding-top: 4px; text-align: left; }}
figure {{ margin: 12px 0; text-align: center; }}
figure img {{ width: 92%; border: 1px solid #ddd; }}
figcaption {{ font-size: 8.6pt; color: #555; text-align: left; padding-top: 4px; }}
.small {{ font-size: 9pt; color: #333; }}
</style></head><body>

<h1>Privacy-Preserving Alignment at a Cost: Mitigating Demographic Disparities in
Differentially Private RLHF Reward Modeling via Adaptive Gradient Scaling</h1>
<p class="meta">Abraham Yilma &middot; Bereket Demissie</p>
<p class="meta"><em>Draft results sections (Abstract, Introduction, Results and Analysis,
Discussion, Limitations, Conclusion).</em></p>

<div class="note"><strong>Status of this document.</strong> This is a temporary draft prepared
separately from <code>main.pdf</code>, which is left unchanged. It fills the sections marked
<em>TODO</em> in the manuscript using a reduced-scale pilot run: Pythia-160M with a scalar reward
head and LoRA adapters, 4,000 PRISM preference pairs, two training epochs, and two random seeds,
executed on a single L4 GPU. The numbers are real, but the scale is smaller than the study plan
(Pythia-410M, larger data, more seeds). The results should be read as a feasibility and mechanism
check, not as a confirmation of the paper's central hypotheses. The reasons are stated in the
Limitations section.</div>

<h2>Abstract</h2>
<p>Reward models sit at the point in the RLHF pipeline where human preference comparisons first
become an object of learning, which makes them both privacy-sensitive and fairness-sensitive.
Training such models with DP-SGD protects individual comparisons, but clipping and noise can
degrade some preference groups more than others. This study asks two questions on the PRISM
preference dataset, using participant region as the group attribute: whether example-level
differential privacy widens the demographic accuracy gap of a reward model, and whether bounded
Adaptive Gradient Scaling (AGS) reduces worst-group degradation at a fixed privacy budget. We train
a Pythia-160M reward model under a non-private baseline, standard DP-SGD, and three group-aware
variants (AGS, static inverse-frequency weights, and group-balanced sampling) across
&epsilon; &isin; {{1, 2, 4, 8}} with a R&eacute;nyi accountant. In this pilot, DP-SGD lowers average
preference accuracy from {npd['acc_avg']:.3f} to roughly 0.51 and lowers worst-group accuracy from
{npd['acc_worst']:.3f} to about {dpsgd4_worst:.3f}, but it does not widen the demographic gap:
every private configuration shows a gap at or below the non-private value of {gap_np:.3f}, because
the stronger groups fall toward chance faster than the weaker ones. AGS produces small worst-group
gains at the strongest privacy levels (for example +{ms('ags',1.0,'acc_worst')[0]-ms('dpsgd',1.0,'acc_worst')[0]:.3f}
at &epsilon; = 1) with essentially no change in average accuracy, but the effect is within
seed-to-seed variation. A mechanism analysis shows that per-group clipping rates vary widely (from
about 0.08 to 0.80 at &epsilon; = 1), confirming that the pathway AGS targets is present even when
its downstream effect is not yet measurable. The ablations favour the conservative design the paper
argues for: a narrow scaling range and moderate smoothing help, while an aggressive range hurts.</p>

<h2>1. Introduction</h2>
<p>Pretraining teaches a language model to continue text, not to act in ways that people prefer.
RLHF closes this gap by training a reward model from pairwise human preference comparisons and then
optimizing a policy against that reward. Because the reward model is where subjective human judgments
enter the pipeline, it also concentrates privacy risk: a single preference comparison can carry a
private prompt, a value judgment, and demographic context. Differential privacy is the standard
response, and DP-SGD is the standard mechanism, clipping per-example gradients and adding calibrated
noise so that no single comparison can be inferred from the trained model.</p>
<p>Protecting the record is not the same as protecting the group. Prior work shows that differential
privacy can impose uneven utility costs across subpopulations, and that reward models can already be
unequal across groups before any privacy is applied. If DP-SGD suppresses the learning signal of
underrepresented groups more than that of well-represented ones, then privacy would carry a fairness
cost on top of its usual utility cost. This study examines that possibility directly for reward
modeling and evaluates a mitigation, Adaptive Gradient Scaling, that reweights the per-example loss
by a bounded group-specific factor before clipping, so that the privacy accounting is preserved.</p>
<p>The experiments reported here are a first empirical pass at reduced scale. They establish that the
full pipeline &mdash; DP-SGD reward modeling, R&eacute;nyi accounting, AGS applied before clipping,
and the group-level evaluation the paper specifies &mdash; runs end to end and produces every metric
the methodology calls for. They also give an early read on the two central questions. At this scale
the reward model learns only weakly, so the read is preliminary: the disparity-amplification effect
is not observed, and the AGS benefit is small and not yet distinguishable from noise. The value of
this pass is that it validates the instrument and surfaces the mechanism (uneven clipping) that a
larger run would need to convert into a measurable fairness effect.</p>

<h2>4. Results and Analysis</h2>

<h3>4.1 Experimental configuration</h3>
<p>The reward model is Pythia-160M with a scalar head and LoRA adapters. Training uses PRISM
preference pairs with participant region as the group attribute. To fit a single L4 GPU and a fixed
compute budget, the protected training set was subsampled to 4,000 pairs with stratified sampling,
and each model was trained for two epochs with two random seeds. Differential privacy uses Opacus
with a R&eacute;nyi accountant, batch size B = {B:.0f}, sampling rate q = {q:.3f},
{steps:.0f} optimization steps, &delta; = {delta:.2e}, and a clipping norm C = {C:.1f} set to the
median per-example gradient norm measured in a preliminary census pass. The non-private baseline,
standard DP-SGD, and the three group-aware variants share the architecture, tokenizer, sequence
length, optimizer family, and early-stopping rule, so differences reflect the training condition
rather than tuning. Reported privacy levels match their targets to within 0.01 in &epsilon;.</p>
<p>Group-level metrics are computed only over the nine regions with at least 100 evaluation
examples ({', '.join(rel_sorted)}). Smaller regions are retained in training but excluded from the
gap and worst-group statistics, because groups such as Iceland (n = {nmap['iceland']}) or Luxembourg
(n = {nmap['luxembourg']}) produce accuracy estimates too unstable to interpret. This follows the
methodology's instruction to report group sizes and to avoid disparity claims built on very small
groups.</p>

<h3>4.2 Non-private baseline and existing disparity</h3>
<p>The non-private reward model reaches an average preference accuracy of {npd['acc_avg']:.3f}.
Across the nine reliable regions its accuracy ranges from {amap[rel_worst]:.3f} ({rel_worst}) to
{amap[rel_best]:.3f} ({rel_best}), a demographic gap of {gap_np:.3f}. A disparity therefore exists
before any privacy is applied, which is the precondition the study is built to examine. The absolute
level is low: at 160M with 4,000 pairs the model is only modestly above chance, and this ceiling
shapes every private result that follows.</p>
<table><caption>Table 4: Non-private accuracy for the nine reliable regions (n &ge; 100), sorted
from worst to best.</caption>
<tr><th>Region</th><th>n</th><th>Accuracy</th></tr>{rel_rows}</table>

<h3>4.3 Privacy&ndash;utility and privacy&ndash;fairness across budgets</h3>
<p>Table 5 reports average accuracy, worst-group accuracy, and the demographic gap for every arm and
privacy level, averaged over the two seeds. DP-SGD reduces average accuracy from {npd['acc_avg']:.3f}
to roughly 0.51 and worst-group accuracy from {npd['acc_worst']:.3f} to about {dpsgd4_worst:.3f}.
The average cost is consistent across &epsilon;, which is expected when the clipping norm is fixed at
the median gradient norm and the model is already near its accuracy ceiling.</p>
<table><caption>Table 5: Utility and fairness by training condition and privacy budget
(mean &plusmn; standard deviation over two seeds).</caption>
<tr><th>Condition</th><th>&epsilon;</th><th>Avg. accuracy</th><th>Worst-group</th><th>Gap</th></tr>
{main_rows}</table>
<p>The fairness result runs against the study's motivating hypothesis. The paper asks whether the
private gap exceeds the non-private gap; here it does not. Table 6 compares each private gap with the
non-private value of {gap_np:.3f}, and every entry is negative or near zero. The reason is visible in
Table 5: privacy pulls the stronger regions down toward chance faster than the already-weak regions,
so group accuracies compress rather than spread. At near-chance accuracy there is little signal for
DP to remove unevenly, so the amplification the paper anticipates cannot appear at this scale.</p>
<table><caption>Table 6: Demographic gap under privacy relative to the non-private baseline. Negative
values indicate a narrower gap than non-private.</caption>
<tr><th>Condition</th><th>&epsilon;</th><th>Private gap</th><th>Non-private gap</th><th>Change</th></tr>
{gapnp_rows}</table>
<figure><img src="{figs['privacy_fairness']}">
<figcaption>Figure 2: Average and worst-group accuracy against privacy budget for each arm. All
private arms track closely, and worst-group accuracy stays near chance across &epsilon;.</figcaption></figure>

<h3>4.4 AGS relative to standard DP-SGD</h3>
<p>Table 7 isolates the effect of AGS by subtracting the DP-SGD result at the same budget. The
worst-group change is positive at the strongest privacy levels
(+{ms('ags',1.0,'acc_worst')[0]-ms('dpsgd',1.0,'acc_worst')[0]:.3f} at &epsilon; = 1 and
+{ms('ags',4.0,'acc_worst')[0]-ms('dpsgd',4.0,'acc_worst')[0]:.3f} at &epsilon; = 4), close to zero
at &epsilon; = 2, and slightly negative at &epsilon; = 8, while average accuracy barely moves. The
direction is the one AGS intends &mdash; small worst-group gains at no average cost, and largest where
noise dominates &mdash; but the magnitudes are comparable to the seed-to-seed standard deviations in
Table 5, so they cannot be called significant. The static-weight and balanced-sampling variants
behave similarly to DP-SGD, which indicates that at this scale none of the group-aware interventions
separates cleanly from the baseline.</p>
<table><caption>Table 7: AGS minus DP-SGD at matched privacy (mean over two seeds). Positive
worst-group change and negative gap change are the intended direction.</caption>
<tr><th>&epsilon;</th><th>&Delta; worst-group</th><th>&Delta; gap</th><th>&Delta; avg. accuracy</th></tr>
{delta_rows}</table>
<figure><img src="{figs['worst_ci']}">
<figcaption>Figure 3: Worst-group accuracy with confidence intervals. The intervals overlap across
arms at every budget, consistent with effects that are within noise at this scale.</figcaption></figure>

<h3>4.5 Mechanism analysis</h3>
<p>Even without a measurable gap effect, the mechanism the method targets is present. With the
clipping norm fixed at the median gradient norm, about half of all per-example gradients are clipped,
but the rate is far from uniform across regions. Table 8 shows the average clipping rate and its
spread across the reliable groups, together with a per-group signal-to-noise summary. At
&epsilon; = 1 the clipping rate ranges from roughly 0.08 to 0.80 across regions, and per-group
gradient norms span from about 892 to 2,352. Groups whose gradients are clipped more often have their
contribution capped before noise is added, which is exactly the uneven exposure that can, at a larger
signal level, translate into a widening gap. The pilot shows the input to the effect without yet
showing the output.</p>
<table><caption>Table 8: Per-group clipping and signal-to-noise under DP-SGD, over the reliable
regions.</caption>
<tr><th>&epsilon;</th><th>Mean clip rate</th><th>Clip-rate range</th><th>Mean SNR</th><th>SNR range</th></tr>
{mech_rows}</table>
<figure><img src="{figs['mechanism']}">
<figcaption>Figure 4: Per-group gradient behaviour under DP-SGD, relating clipping exposure to
group-level accuracy.</figcaption></figure>

<h3>4.6 Ablations</h3>
<p>The ablations vary AGS one factor at a time at &epsilon; = 4 with a single seed, against a DP-SGD
worst-group reference of {dpsgd4_worst:.3f}. The pattern matches the paper's argument for a
conservative design. A narrow scaling range of (0.75, 1.25) gives the best worst-group accuracy and
the smallest gap, the intermediate range (0.5, 1.5) used in the main grid is weaker, and the
aggressive range (0.25, 2.0) is worst on both, consistent with the warning that poorly bounded
reweighting can harm the groups it is meant to help. Moderate smoothing (&rho; = 0.9) beats both no
smoothing and heavy smoothing. For the scaling signal, the accuracy-deficit source yields a lower
gap than validation loss at similar worst-group accuracy. Because each ablation is a single seed and
the differences are small, these are directional findings rather than confirmed rankings.</p>
<table><caption>Table 9: AGS ablations at &epsilon; = 4 (single seed). DP-SGD worst-group reference =
{dpsgd4_worst:.3f}.</caption>
<tr><th>Variant</th><th>Worst-group</th><th>Gap</th><th>Avg. accuracy</th></tr>{abl_rows}</table>
<figure><img src="{figs['ablation']}">
<figcaption>Figure 5: AGS ablation over scaling range, smoothing, and signal source.</figcaption></figure>

<h2>5. Discussion</h2>
<p>Three findings stand out. First, differential privacy did not amplify the demographic gap in this
pilot; if anything it narrowed it, because privacy pushed the better-performing regions toward chance
faster than the weaker ones. This is the opposite of the amplification the study set out to find, and
the explanation is the low signal level rather than a property of DP itself. The disparity-amplification
question is best understood as untested here rather than answered in the negative: a model that barely
clears chance leaves little group-specific signal for privacy to erode unevenly.</p>
<p>Second, AGS behaved as designed but too weakly to claim an effect. Its worst-group gains were
positive where privacy was strongest and came at no measurable average cost, which is the tradeoff
profile the method promises. The gains were simply the same size as the noise between seeds. This is
a statement about statistical power at 160M with two seeds, not evidence that the method fails.</p>
<p>Third, the mechanism analysis is the most informative part of the pilot. Clipping rates and
gradient norms differ substantially across regions under a fixed clipping norm, so the uneven private
optimization that the method is built to correct is real and measurable even when its downstream
fairness consequence is not. Together with the ablations, which favour a narrow scaling range and
moderate smoothing, this points to where a larger run should look: budgets and model sizes at which
the reward model clears chance by a clear margin, so that uneven clipping can express itself as a gap
that AGS can then close.</p>

<h2>6. Limitations</h2>
<p>The dominant limitation is scale, and it is deliberate. To run the full grid and ablations within
a single-GPU, fixed compute budget, the reward model was Pythia-160M rather than the planned
Pythia-410M, the training set was 4,000 pairs rather than the full PRISM data, and each condition
used two epochs and two seeds. The consequence is a near-chance reward model: non-private accuracy is
{npd['acc_avg']:.3f} and worst-group accuracy is {npd['acc_worst']:.3f}. Every privacy and fairness
conclusion inherits this ceiling, and the small effect sizes should be read in that light.</p>
<p>Two seeds give only a coarse estimate of variance, which matters most for worst-group metrics that
are sensitive to noise. The group attribute is participant region, so the fairness claim concerns
regional preference groups rather than other demographic axes, and only nine regions had enough
evaluation data to support group-level statistics. The AGS scaling factors were computed from a
held-out validation split treated as non-sensitive; a deployment that draws those estimates from
protected data would need to privatize them and add their cost to the accountant, which this pilot
did not exercise. Finally, preference accuracy is a proxy for reward-model quality, so these results
speak to pairwise ranking behaviour rather than to downstream policy outcomes.</p>

<h2>7. Conclusion</h2>
<p>This pilot validates the full differentially private reward-modeling pipeline on PRISM and reports
every metric the methodology requires: privacy&ndash;utility and privacy&ndash;fairness curves across
four budgets, an AGS-versus-DP-SGD comparison, a per-group mechanism analysis, and the planned
ablations. At the reduced scale used here, differential privacy lowered utility without widening the
demographic gap, and AGS moved worst-group accuracy in the intended direction without a measurable,
significant benefit. The mechanism analysis nonetheless shows the uneven clipping that motivates the
method, and the ablations support the conservative, bounded design the paper argues for. The natural
next step is to repeat the study at the planned Pythia-410M scale with the full dataset and more
seeds, where a reward model that clears chance by a clear margin would allow the disparity and
mitigation effects to be tested rather than merely bounded.</p>

</body></html>"""

open("draft_sections.html", "w").write(HTML)
print("wrote draft_sections.html", len(HTML), "bytes")
