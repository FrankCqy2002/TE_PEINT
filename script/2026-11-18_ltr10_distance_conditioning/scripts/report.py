"""Plot and report completed inference measurements; no fitting or selection."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


class ConditioningReport:
    def run(self):
        rows = json.loads((ROOT/"results/summary.json").read_text())
        receipt = json.loads((ROOT/"results/receipt.json").read_text())
        assert receipt["status"] == "passed" and not receipt["train_weights"] and not receipt["test_used"]
        colors = {"original": "#bf5a28", "clean_target_only": "#16769b"}
        labels = {"original": "Original masked-source model", "clean_target_only": "After one clean-source training epoch"}
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
        for model in colors:
            selected = sorted([r for r in rows if r["model"] == model and r["precision"] == "bfloat16" and r["condition"] == "observed"], key=lambda r:r["mask_rate"])
            axes[0].plot([r["mask_rate"]*100 for r in selected], [r["bits_per_base"] for r in selected], "o-", color=colors[model], label=labels[model])
            for precision, style in [("bfloat16", "-"), ("float32", "--")]:
                selected = sorted([r for r in rows if r["model"] == model and r["mask_rate"] == 0 and r["precision"] == precision and r["condition"].startswith("constant_")], key=lambda r:float(r["condition"].split("_")[1]))
                axes[1].plot([float(r["condition"].split("_")[1]) for r in selected], [r["mean_prediction_total_variation"]*100 for r in selected], style, color=colors[model], label=f'{"Original" if model=="original" else "Clean-source"}, {precision.upper()}')
        axes[0].set(xlabel="Source letters replaced with N (%)", ylabel="Validation bits per base (lower is better)", title="Input masking changes which model works best")
        axes[1].set(xlabel="Distance supplied to every pair", ylabel="Mean change in predicted distribution (%)", title="Distance response remains weak in FP32")
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle("Same 128 validation pairs; no test evaluation or retraining", fontsize=11)
        fig.savefig(ROOT/"results/conditioning_diagnostics.png", dpi=180)
        fig.savefig(ROOT/"results/conditioning_diagnostics.pdf")
        plt.close(fig)
        report = REPO/"reports/te_evolution/ltr10_prediction/2026-11-18_distance_conditioning.html"
        report.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Source masking and distance conditioning</title>
<style>body{{font:17px/1.6 system-ui;max-width:1050px;margin:40px auto;padding:0 20px;color:#18222c}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border-bottom:1px solid #ccd4dc;text-align:left}}img{{width:100%}}code{{font-size:.9em}}</style>
<h1>Source masking and evolutionary distance</h1>
<p><b>Masked training does not require masked validation or testing.</b> My earlier description of a “training–evaluation mismatch” was too broad if read as a general rule. Different inputs during training and inference are normal for denoising objectives. Our measurements instead show that this specific frozen-Evo-2 adapter learned an undesirable dependence on the corrupted feature distribution.</p>
<h2>What source masking changes here</h2>
<p>The pipeline replaces 15% of source letters with the DNA unknown-base token N before the frozen encoder runs. Target prediction and source reconstruction both use those corrupted source features. Evo 2 is an autoregressively pretrained model; this is different from using ESM's pretrained mask token in PEINT. Contextual features change beyond the hidden positions. On this sample, at unmasked positions, mean feature cosine similarity between clean and 15%-masked inputs is 0.103; 97.6% of these positions have cosine below 0.9. These are representation measurements, not claims that the underlying biological sequence changed.</p>
<p>The following are inference results on the same 128 validation pairs, distinct from the previous 256-pair diagnostic:</p>
<table><tr><th>Saved model</th><th>Clean source</th><th>15% masked source</th></tr><tr><td>Original masked-source model</td><td>0.567150 bits/base</td><td>0.323488</td></tr><tr><td>After one clean-source, target-only epoch</td><td>0.268556</td><td>0.353522</td></tr></table>
<p>The preference reverses after clean-source training. This supports adaptation to the respective feature distributions. It does not prove that all masking is harmful or that the auxiliary reconstruction objective must be removed. The earlier controlled trial retained reconstruction while making target conditioning clean and improved validation from 0.538260 to 0.299735, compared with 0.271113 when also removing reconstruction. That single warm-started epoch does not settle long-run regularization or generalization.</p>
<h2>The exact distance path</h2>
<ol><li>Read the tree path distance in substitutions per base and store it in a float32 tensor. There is no integer conversion, rescaling, clipping, normalization or missing batch assignment.</li>
<li>Form 128 fixed frequencies, geometrically spaced from 10<sup>−5</sup> to 0.25. Construct a 256-value vector <code>e(d) = [cos(d f), sin(d f)]</code>. This is a buffer, not a learned distance encoder.</li>
<li>Add that vector once, identically at every target position: <code>h[j] = letter_embedding(y[j−1]) + length_embedding(log(1+L)) + e(d)</code>. START replaces the previous letter at the first position.</li>
<li>Pass the result through two decoder blocks, each with normalization, causal self-attention, source cross-attention and a feedforward network. Distance is not explicitly supplied again inside those blocks. A final normalization and four-letter head produce the DNA probabilities.</li></ol>
<p>The downstream weights can learn to use a fixed embedding; fixed does not mean disconnected. Autograd confirms a nonzero derivative of prediction loss with respect to distance in both saved models. The distance values are informative: their correlation with aligned mismatch fraction in training is 0.9798.</p>
<h2>The scale is poorly matched to these short distances</h2>
<p>Training distance median is 0.015178, the 90th percentile 0.097351, and the maximum 0.647533. At the median, the largest phase is only 0.003795 radians. The distance vector differs from its zero-distance value by RMS 0.000618, or 0.0874% of the zero-distance vector's norm. Most cosine coordinates are almost one and sine coordinates almost zero. Thus much of the added vector acts like a constant offset rather than an informative distance signal.</p>
<p>In the original model, average RMS magnitudes are about 0.310 for previous-letter input and 0.750 for length input; the distance-dependent change is much smaller. Normalization does not erase it: first-layer normalization retains a nonzero change. BF16 Q/K/V projections quantize many small differences, but do not disconnect the path. Importantly, FP32 decoding with exactly the same source memories does not restore substantial distance use.</p>
<table><tr><th>Supplied distance</th><th>Original model, BF16</th><th>Original model, FP32</th></tr><tr><td>Observed</td><td>0.567150</td><td>0.567158</td></tr><tr><td>Zero for every pair</td><td>0.567805</td><td>0.567859</td></tr><tr><td>Permuted within each batch</td><td>0.567514</td><td>0.567546</td></tr><tr><td>0.65 for every pair</td><td>0.568705</td><td>0.568633</td></tr></table>
<p>These are balanced validation bits/base. The explicit 0.65 stress test is approximately the maximum training distance and is not the true distance of these pairs. It changes the original model's predicted distribution by mean total variation 2.26% and argmax calls at 1.90% of positions. Setting true distances to zero changes mean distribution mass by only 0.196%. The response is weak, not literally absent. After clean-source training the corresponding zero-distance change is 0.103%; correcting masking did not solve distance conditioning.</p>
<img src="{ROOT/'results/conditioning_diagnostics.png'}" alt="Masking and distance sensitivity curves">
<p>The right panel reports mean total variation relative to predictions using each pair's observed distance: half the sum of absolute differences between the four DNA probabilities, averaged with the established species/group weights. The plotted FP32 comparison changes decoder arithmetic only; it reuses identical frozen features and source memories.</p>
<h2>What PEINT actually does</h2>
<p>The pinned <a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer_modules.py">PEINT time embedder</a> uses the same frequency range, and its <a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py">decoder adds time to token embeddings</a>. Its transition builder stores summed branch lengths without a multiplier; its dataset applies a minimum time of 0.005. Our code preserves actual near-zero distances instead. That difference does not justify blindly clamping our data, which would remove genuine small-distance information.</p>
<p>Also, PEINT's <a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_training.py">training module</a> uses the same masking collator for training and validation. That validation measures the masked training task; it is not a requirement to mask the input in a clean conditional prediction benchmark. We should distinguish those evaluation questions explicitly.</p>
<h2>Recommended next checks and architecture choice</h2>
<p>Before claiming distance-conditioned evolutionary constraint, make distance numerically substantial using a scale determined from training data only, then a small learned projection. A separate condition in each decoder block is a candidate to compare with a single input addition. Retain an explicitly documented zero-distance behavior. Compare the resulting model with an otherwise matched model trained without distance, and check whether predicted change probabilities respond appropriately to increasing distance. Do not simply multiply distance during inference on the existing trained model.</p>
<p>These recommendations require a new controlled training comparison; the present audit did not select a scale or change any architecture. Scale, limited distance variation and redundancy with source/target-prefix information are possible contributors to weak distance use. The audit identifies a weakly used, small input signal, not a uniquely proven cause of every modeling limitation.</p>
<p><a href="{ROOT/'README.md'}">Reproduction and results</a> · <a href="{ROOT/'config/audit.yaml'}">YAML settings</a> · <a href="{ROOT/'results/receipt.json'}">Audit receipt</a> · <a href="{ROOT/'results/conditioning_diagnostics.pdf'}">PDF figure</a></p>
<p>Inference only; 128 validation pairs; no test evaluation; no weight updates. Runtime {receipt['elapsed_seconds']:.1f} seconds. All original checkpoint hashes were unchanged.</p></html>''')
        return {"report": str(report), "figure": str(ROOT/"results/conditioning_diagnostics.png")}


if __name__ == "__main__":
    print(json.dumps(ConditioningReport().run(), indent=2))
