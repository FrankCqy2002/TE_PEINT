#!/usr/bin/env python3
"""Independently audit the paired DNA design and endpoint score arithmetic.

This verifier deliberately does not import the panel constructor or inference
driver. It reconstructs mutations and PWM scores from strings and checks paired
controls from their actual substitutions, rather than trusting stored labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
BASES = "ACGT"
GEOMETRIES = {"native", "move_60", "move_90", "sham_60", "sham_90"}
STATES = {"on", "off1", "off2", "sham1", "sham2"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences(before: str, after: str) -> list[tuple[int, str, str]]:
    assert len(before) == len(after)
    return [(i, a, b) for i, (a, b) in enumerate(zip(before, after)) if a != b]


class IndependentAudit:
    """Validate complete within-background comparisons, with no GPU required."""

    def __init__(self, config: Path):
        self.config_path = config
        self.cfg = yaml.safe_load(config.read_text())
        self.output = ROOT / self.cfg["output"]
        self.manifest = ROOT / self.cfg["selection"]
        self.records = [json.loads(s) for s in self.manifest.read_text().splitlines()]
        self.models = json.loads((ROOT / self.cfg["motif_models"]).read_text())
        self.fosb = np.asarray(self.models["FOSB.H14CORE.1.M.C"]["pwm"], dtype=float).T
        self.p53 = np.asarray(self.models["P53.H14CORE.0.P.B"]["pwm"], dtype=float).T
        self.p53_threshold = float(self.models["P53.H14CORE.0.P.B"]["threshold"])
        self.fosb_threshold = float(self.models["FOSB.H14CORE.1.M.C"]["threshold"])
        self.report = {"status": "running", "manifest_sha256": digest(self.manifest),
                       "checks": [], "backgrounds": len(self.records)}

    @staticmethod
    def score(word: str, weights: np.ndarray) -> float:
        assert len(word) == len(weights)
        return float(sum(weights[i, BASES.index(b)] for i, b in enumerate(word)))

    def overlapping_p53(self, source: str, start: int, end: int) -> list:
        hits = []
        for pos in range(max(0, start - 20), min(len(source) - 21, end - 1) + 1):
            for strand, weights in (("+", self.p53), ("-", self.p53[::-1, ::-1])):
                score = self.score(source[pos:pos+21], weights)
                if score > self.p53_threshold:
                    hits.append((pos, strand, score))
        return hits

    def design(self):
        assert self.records and len({r["sample_id"] for r in self.records}) == len(self.records)
        assert len({r["source_group"] for r in self.records}) == len(self.records)
        context_count = 0
        counts = Counter()
        mutation_checks = 0
        for record in self.records:
            original = record["source"]
            assert set(original) <= set(BASES)
            anchor = record["source_p53"]
            assert anchor["strand"] == "+", "Current pilot requires native direct + orientation"
            p, q = anchor["start"], anchor["end"]
            assert q - p == 21
            contexts = {(c["geometry"], c["p53_state"]): c for c in record["contexts"]}
            assert len(record["contexts"]) == len(contexts) == 25
            assert set(contexts) == {(g, s) for g in GEOMETRIES for s in STATES}
            native = contexts["native", "on"]
            assert native["source"] == original
            word = original[native["motif_start"]:native["motif_end"]]
            assert len(word) == 11 and self.score(word, self.fosb) > self.fosb_threshold
            native_spacing = native["motif_start"] + 5 - (p + 10)
            assert 34 <= native_spacing <= 38
            canonical_mutations = None
            for geometry in sorted(GEOMETRIES):
                on = contexts[geometry, "on"]
                assert Counter(on["source"]) == Counter(original), "Block swap changed composition"
                assert on["source"][p:q] == original[p:q]
                if geometry.startswith("sham_"):
                    assert on["motif_start"] == native["motif_start"]
                    assert on["source"] != original, "No-op background swap"
                if geometry.startswith("move_"):
                    assert on["motif_start"] + 5 - (p + 10) == int(geometry.split("_")[1])
                    assert on["source"] != original, "No-op motif move"
                for state in sorted(STATES):
                    ctx = contexts[geometry, state]
                    z = ctx["source"]
                    a, b = ctx["motif_start"], ctx["motif_end"]
                    assert len(z) == len(original) and set(z) <= set(BASES)
                    assert z[a:b] == word and b-a == 11
                    assert float(ctx["spacing_bp"]) == a+5-(p+10)
                    score = self.score(z[p:q], self.p53)
                    changed = differences(on["source"], z)
                    if state.startswith("off"):
                        assert 1 <= len(changed) <= 3
                        assert all(p <= pos < q for pos, _, _ in changed)
                        assert score <= self.p53_threshold
                        assert not self.overlapping_p53(z, p, q), "Residual overlapping p53 hit"
                    elif state.startswith("sham"):
                        assert z[p:q] == original[p:q]
                        assert score > self.p53_threshold
                        off = contexts[geometry, "off"+state[-1]]
                        off_changes = differences(on["source"], off["source"])
                        assert Counter((x,y) for _,x,y in changed) == Counter((x,y) for _,x,y in off_changes)
                        assert all(not p <= pos < q and not a <= pos < b for pos, _, _ in changed)
                    else:
                        assert not changed and score > self.p53_threshold
                    observed = []
                    assert len(ctx["mutations"]) == 33
                    assert len({m["mutation_id"] for m in ctx["mutations"]}) == 33
                    for mutation in ctx["mutations"]:
                        i, ref, alt = mutation["position"], mutation["ref"], mutation["alt"]
                        assert a <= i < b and z[i] == ref and alt in BASES and alt != ref
                        delta = self.fosb[i-a, BASES.index(alt)] - self.fosb[i-a, BASES.index(ref)]
                        assert abs(float(mutation["pwm_delta"]) - delta) < 1e-10
                        y = z[:i] + alt + z[i+1:]
                        assert differences(z, y) == [(i, ref, alt)]
                        observed.append((mutation["mutation_id"], i-a, ref, alt, round(float(delta),10)))
                        mutation_checks += 1
                    observed.sort()
                    if canonical_mutations is None:
                        canonical_mutations = observed
                    assert canonical_mutations == observed, "Unmatched target mutations across conditions"
                    context_count += 1
            assert contexts["native", "off1"]["source"] != contexts["native", "off2"]["source"]
            counts[record["exposure_stratum"]] += 1
        self.report.update(contexts=context_count, mutation_designs_checked=mutation_checks,
                           exposure_counts=dict(counts))
        self.report["checks"].extend(["complete_paired_factorial", "same_motif_word_and_mutations",
            "length_and_swap_composition", "p53_intact_and_disrupted_PWM",
            "no_replacement_overlapping_p53_hits", "matched_background_substitutions",
            "distinct_recorded_groups", "independent_PWM_recalculation"])

    def scores(self):
        path = self.output / "per_mutation_scores.tsv"
        expected_distances = set(map(float, self.cfg["distances"]["values"]))
        contexts = {(r["sample_id"], c["context_id"]): c for r in self.records for c in r["contexts"]}
        seen = set()
        errors = []
        weakening = defaultdict(list)
        arrays = {}
        for key, context in contexts.items():
            path_array = self.output / "endpoint_scores" / ("__".join(key)+".npz")
            metadata = json.loads(path_array.with_suffix(".json").read_text())
            assert metadata["array_sha256"] == digest(path_array)
            assert metadata["context"] == context and metadata["numerical_checks"]["passed"]
            assert metadata["fingerprint"]["selection_sha256"] == digest(self.manifest)
            assert metadata["fingerprint"]["config_sha256"] == digest(self.config_path)
            assert metadata["fingerprint"]["script_sha256"] == digest(HERE/"scripts/run_inference.py")
            candidates = [context["source"]]
            for mutation in context["mutations"]:
                z, p = context["source"], mutation["position"]
                candidates.append(z[:p]+mutation["alt"]+z[p+1:])
            assert metadata["candidate_hashes"] == [hashlib.sha256(y.encode()).hexdigest() for y in candidates]
            with np.load(path_array, allow_pickle=False) as saved:
                arrays[key] = {k: saved[k] for k in saved.files}
        with path.open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = row["sample_id"], row["context_id"]
                assert key in contexts
                ctx = contexts[key]
                m = next(m for m in ctx["mutations"] if m["mutation_id"] == row["mutation_id"])
                d = float(row["distance"])
                assert d in expected_distances
                uid = (*key, m["mutation_id"], d)
                assert uid not in seen
                seen.add(uid)
                for field in ("geometry", "p53_state"):
                    assert row[field] == str(ctx[field])
                assert float(row["spacing_bp"]) == float(ctx["spacing_bp"])
                assert abs(float(row["pwm_delta"])-float(m["pwm_delta"])) < 1e-10
                reference = float(row["reference_log2p"])
                mutant = float(row["mutant_log2p"])
                penalty = float(row["penalty_bits"])
                assert np.isfinite([reference, mutant, penalty]).all()
                assert reference <= 0 and mutant <= 0
                errors.append(abs((reference-mutant)-penalty))
                errors.extend([
                    abs(penalty-float(row["dna_penalty_bits"])-float(row["end_penalty_bits"])),
                    abs(float(row["dna_penalty_bits"])-float(row["mutated_base_penalty_bits"])-float(row["downstream_dna_penalty_bits"])),
                ])
                di = self.cfg["distances"]["values"].index(d)
                mi = ctx["mutations"].index(m)+1
                errors.extend([abs(reference-arrays[key]["total_log2p"][di,0]),
                               abs(mutant-arrays[key]["total_log2p"][di,mi])])
                if float(m["pwm_delta"]) < 0:
                    weakening[(row["sample_id"], row["geometry"], row["p53_state"], d)].append(penalty)
        assert len(seen) == len(contexts)*33*len(expected_distances)
        assert max(errors) < 1e-9
        self.report.update(score_rows=len(seen), maximum_penalty_arithmetic_error=max(errors),
                           scores_sha256=digest(path))
        self.report["checks"].append("complete_unique_endpoint_contrasts_and_loglikelihood_arithmetic")
        self.report["checks"].extend(["endpoint_arrays_metadata_and_candidate_hashes", "DNA_END_and_downstream_decomposition"])
        contrast_path = self.output / "spacing_contrasts_by_background.tsv"
        if contrast_path.exists():
            contrast_errors = []
            def effect(sid, geometry, distance):
                means = {state: float(np.mean(weakening[sid,geometry,state,distance])) for state in STATES}
                off = (means["off1"]+means["off2"])/2
                sham = (means["sham1"]+means["sham2"])/2
                return sham-off, means["on"]-off
            with contrast_path.open() as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if row["mutation_family"] != "motif_weakening":
                        continue
                    sid, d = row["sample_id"], float(row["distance"])
                    offset = row["alternative_spacing_bp"]
                    native, raw_native = effect(sid,"native",d)
                    moved, raw_moved = effect(sid,"move_"+offset,d)
                    sham, _ = effect(sid,"sham_"+offset,d)
                    expected = {"total_adjusted_spacing_contrast_bits": native-moved,
                                "total_unadjusted_spacing_contrast_bits": raw_native-raw_moved,
                                "total_background_swap_sensitivity_spacing_contrast_bits": sham-moved}
                    contrast_errors.extend(abs(float(row[k])-v) for k,v in expected.items())
            assert contrast_errors and max(contrast_errors) < 1e-9
            self.report["maximum_independent_spacing_contrast_error"] = max(contrast_errors)
            self.report["checks"].append("independently_recomputed_p53_and_spacing_contrast_signs")

    def run(self, design_only=False):
        self.design()
        if not design_only:
            self.scores()
        self.report["status"] = "passed"
        self.report["design_only"] = design_only
        target = self.output / ("independent_design_audit.json" if design_only else "independent_audit.json")
        target.write_text(json.dumps(self.report, indent=2, allow_nan=False)+"\n")
        print(json.dumps(self.report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config/pilot.yaml")
    parser.add_argument("--design-only", action="store_true")
    args = parser.parse_args()
    IndependentAudit(args.config).run(args.design_only)
