"""Summarize completed diagnostic evidence without launching more analysis."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from pathlib import Path
import numpy as np

from context import ROOT, REPO, OLD, SHUFFLED, save_json, sha256


class DiagnosisReport:
    def read(self, name):
        return json.loads((ROOT / "results" / name).read_text())

    def run(self):
        data = self.read("data_audit.json")
        model = self.read("model_diagnosis.json")
        trial = self.read("controlled_trial/receipt.json")
        classical = self.read("test_subset_baseline.json")
        validation = self.read("validation_baseline.json")
        sampler = json.loads((SHUFFLED / "results/convergence/sampler_checks.json").read_text())
        reporting = json.loads((SHUFFLED / "results/convergence/reporting_checks.json").read_text())
        old_protocol = json.loads((OLD / "results/convergence/frozen_protocol.json").read_text())
        assert data["status"] == model["status"] == trial["status"] == sampler["status"] == reporting["status"] == "passed"
        assert trial["each_training_pair_seen_exactly_once"] and trial["steps_per_arm"] == 638
        counts = np.load(ROOT / "results/controlled_trial/training_draw_counts.npy")
        assert counts.shape == (10195,) and (counts == 1).all()
        assert not trial["test_used"] and trial["frozen_unchanged"]
        assert trial["initial_checkpoint_sha256"] == model["checkpoint_sha256"]
        assert trial["sampler_sha256"] == sampler["sampler_sha256"] == sha256(SHUFFLED / "scripts/sampling.py")
        assert data["input_sha256"] == model["input_sha256"] == trial["input_sha256"]
        for path, digest in old_protocol["source_sha256"].items():
            assert sha256(REPO / path) == digest, f"Historical frozen source changed: {path}"
        for path, digest in reporting["source_sha256"].items():
            assert sha256(path) == digest, f"Reporting checks are stale: {path}"
        trace = list(csv.DictReader((ROOT / "results/controlled_trial/training.tsv").open(), delimiter="\t"))
        assert len(trace) == 3 * 638
        for arm in trial["settings"]["arms"]:
            rows = [r for r in trace if r["arm"] == arm]
            assert [int(r["step"]) for r in rows] == list(range(1, 639))
            assert sum(int(r["batch_size"]) for r in rows) == 10195
            assert all(math.isfinite(float(r[k])) for r in rows for k in ["loss", "gradient_norm", "target_ce", "source_mlm_ce"])
        initial = [x["balanced_bits_per_base"] for x in trial["initial"].values()]
        assert max(initial) - min(initial) < 1e-7

        titles = {"masked_target_plus_mlm": "Masked source + reconstruction (control)",
                  "clean_target_plus_mlm": "Clean source + separate reconstruction",
                  "clean_target_only": "Clean source; target prediction only"}
        table_rows = "\n".join(f"<tr><td>{titles[k]}</td><td>{v['balanced_bits_per_base']:.6f}</td><td>{v['balanced_accuracy']:.2%}</td></tr>"
                                 for k, v in trial["final"].items())
        test = model["interventions"]["test"]
        control = trial["final"]["masked_target_plus_mlm"]["balanced_bits_per_base"]
        clean_aux = trial["final"]["clean_target_plus_mlm"]["balanced_bits_per_base"]
        clean_only = trial["final"]["clean_target_only"]["balanced_bits_per_base"]
        contrast = {"clean_conditioning_improvement_with_auxiliary_fixed": control - clean_aux,
                    "removing_auxiliary_improvement_with_clean_conditioning_fixed": clean_aux - clean_only}
        save_json(ROOT / "results/controlled_contrasts.json", contrast)
        result_root = ROOT / "results"
        output = REPO / "reports/te_evolution/ltr10_prediction/2026-11-18_evo2_diagnosis.html"
        output.parent.mkdir(parents=True, exist_ok=True)
        document = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>LTR10 Evo 2 failure diagnosis — 18 November 2026</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;max-width:1050px;margin:45px auto;padding:0 25px;color:#18222c}}h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:10px;border-bottom:1px solid #ccd4dc;text-align:left}}.note{{background:#eef4f8;padding:16px}}code{{font-size:.9em}}a{{color:#14659b}}</style>
<h1>Why the Evo 2 model fell behind the classical baseline</h1>
<p>The poor test result is real. The largest directly observed problem is a mismatch between training with corrupted source DNA and evaluating with clean DNA. The model also struggles to copy source letters and to generalize to the held-out branch. Ordinary shuffled sampling is now implemented and has been exercised in actual GPU training.</p>
<p class="note">The user intentionally stopped the original run. It remains stopped and preserved. This investigation did not restart full training or establish convergence, evolutionary constraint, or superiority to the baseline.</p>
<h2>The comparison was valid</h2>
<p>All 3,012 test pairs have matching source/target IDs, scored regions, target lengths, tree distances and evaluation weights. The classical baseline is <b>0.375924 bits/base</b>; the epoch-20 neural model is <b>1.214821</b>. Lower is better. Uniform pair averaging gives 0.375712 versus 1.215769, so the averaging scheme does not explain the gap.</p>
<p>The baseline reads exact source letters, allows substitutions, insertions and deletions, and sums possible alignments. Its two fitted rates use training data only. Both models condition on observed target length. About 95% of scored test bases match their aligned source, making copying with occasional changes a strong comparator.</p>
<h2>The source-mask mismatch</h2>
<p>At the stopped best-validation checkpoint (update {model['checkpoint_step']:,}), I selected 256 rows per fold before examining model predictions. On these same test rows, clean-source loss is <b>{test['clean_source']['balanced_bits_per_base']:.6f}</b>, versus <b>{test['masked_source_15pct']['balanced_bits_per_base']:.6f}</b> when 15% of source letters are replaced with N as during training. The matched classical subset score is {classical['balanced_bits_per_base']:.6f}. The same direction of change occurs on training and validation examples.</p>
<p>Masking hides information, so its large benefit here indicates that the trained adapter expects the corrupted-input representation. This does not make masking at inference a satisfactory fix. It motivates training target prediction on the clean source that will be used for evaluation, and testing the reconstruction objective separately.</p>
<h2>Controlled training with ordinary shuffling</h2>
<p>Three versions started from identical saved weights, each with fresh AdamW, learning rate 0.0003, weight decay 0.01, gradient clipping 1, batch 16, BF16, and frozen Evo 2 block 14. Each saw every one of the 10,195 training pairs exactly once: 637 full batches and one batch of three. The example order and dropout draws were matched. One clean and one masked frozen feature calculation per batch were shared across versions to avoid redundant work. Test data were not evaluated or used to choose any diagnostic weights.</p>
<p>All three started at <b>{initial[0]:.6f} validation bits/base</b> on the same 256 clean validation rows. After one epoch:</p>
<table><thead><tr><th>Training version</th><th>Validation bits/base</th><th>Base accuracy</th></tr></thead><tbody>{table_rows}<tr><td>Classical comparator, unchanged fitted parameters</td><td>{validation['balanced_bits_per_base']:.6f}</td><td>not calculated</td></tr></tbody></table>
<p>With reconstruction retained, changing target conditioning from masked to clean changes loss by {clean_aux-control:+.6f} bits/base. With clean conditioning fixed, removing reconstruction changes it by {clean_only-clean_aux:+.6f}. These are controlled results for one warm-started epoch and one seed; they do not establish a best architecture or final test performance.</p>
<p>The three-arm trial took {trial['elapsed_seconds']/60:.2f} minutes total, including loading and validation, and {trial['training_seconds']/60:.2f} minutes for optimization. This joint time is not an estimate for a single production model or convergence.</p>
<h2>Other measured weaknesses</h2>
<ul><li><b>Source copying:</b> with the source interval itself as the desired target and distance zero, test-source accuracy is {test['exact_copy_zero_distance']['balanced_accuracy']:.2%}. Swapping source memories raises ordinary test loss from {test['clean_source']['balanced_bits_per_base']:.3f} to {test['wrong_source']['balanced_bits_per_base']:.3f}; the source helps, but the decoder does not use it reliably enough.</li>
<li><b>Source-letter readability:</b> training-only linear classifiers obtain {model['letter_probes']['raw']['test']['accuracy']:.2%} test accuracy from raw Evo 2 features, {model['letter_probes']['adapter']['test']['accuracy']:.2%} after projection, and {model['letter_probes']['memory']['test']['accuracy']:.2%} after the source Transformers. This measures linear readability, not proof that information is irreversibly absent.</li>
<li><b>Distance:</b> setting distance to zero changes diagnostic loss from {test['clean_source']['balanced_bits_per_base']:.6f} to {test['zero_distance']['balanced_bits_per_base']:.6f}. Useful distance-dependent evolution has not been demonstrated.</li>
<li><b>Branch shift:</b> 3,008 of 3,012 test targets are annotated LTR10F, versus 16 training and six validation targets. The median test pair identity is nevertheless 98.36%. A source-copying rule can generalize across this shift; a predictor relying heavily on familiar sequence patterns may not. The frozen split was not changed.</li>
<li><b>Sampling exposure:</b> after 240,064 old draws, 1,167 training rows had never appeared. Nearly all were in LTR10C; all 16 LTR10F training rows had appeared. This follows from the earlier group-balancing specification, and is not proof that sampling alone caused the test gap. The new loader removes those omissions.</li></ul>
<h2>What pretraining did and did not supply</h2>
<p>This implementation uses an intermediate Evo 2 MLP output, compresses 4,096 features to 256, and trains new decoder letter embeddings and a new output head. It does not inherit Evo 2's complete pretrained DNA predictor. <a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py">PEINT's implementation</a> instead reuses final pretrained hidden states, token embeddings and the pretrained language head. Our source pretraining alone therefore cannot guarantee beating an explicit copying model.</p>
<h2>Practical next step and limits</h2>
<p>Use ordinary shuffled epochs and make the target-conditioning input consistent between training and evaluation. Treat source reconstruction as a separately controlled choice. Before another long run, require diagnostic reporting of clean versus masked input, exact copying, source ablation and distance sensitivity. Stronger letter-preserving representations or a copying mechanism are possible subsequent experiments; they have not been selected or installed here.</p>
<p>The original pilot established decreasing loss, numerical validity and frozen weights, but did not expose this input mismatch or establish copying/generalization quality. The present diagnosis adds those missing observations. It does not prove every implementation issue absent, nor explain the entire remaining gap. Validation is randomly sampled within the development branches and includes many reversals of training pairs, whereas testing holds out a branch; validation improvement cannot substitute for branch generalization. Test results used in this investigation are post hoc diagnostics and cannot be called untouched confirmation for changes motivated by them. No generation, interaction analysis or biological constraint validation was run.</p>
<h2>Evidence and reproduction</h2>
<p><a href="{ROOT / 'README.md'}">Experiment README and exact commands</a> · <a href="{ROOT / 'config/controlled_trial.yaml'}">Controlled-trial YAML</a> · <a href="{result_root / 'model_diagnosis.json'}">Checkpoint diagnostics</a> · <a href="{result_root / 'controlled_trial/receipt.json'}">Training receipt</a> · <a href="{SHUFFLED / 'scripts/sampling.py'}">Ordinary shuffled loader</a></p>
<p><a href="{model['run_url']}">Diagnostic W&amp;B run</a> · <a href="{trial['run_url']}">Controlled-trial W&amp;B run</a></p>
</html>'''
        output.write_text(document)
        paths = [*ROOT.glob("scripts/*.py"), *ROOT.glob("config/*.yaml"), ROOT / "README.md"]
        evidence = {"status": "passed", "matched_test_rows": True, "historical_frozen_sources_unchanged": True,
                    "ordinary_loader_checked_and_used": True, "controlled_trial_all_rows_once_each_arm": True,
                    "all_training_losses_and_gradients_finite": True, "test_not_used_in_controlled_training": True,
                    "report": str(output), "source_sha256": {str(p): sha256(p) for p in paths}}
        save_json(ROOT / "results/completion_audit.json", evidence)
        return evidence


if __name__ == "__main__":
    print(json.dumps(DiagnosisReport().run(), indent=2))
