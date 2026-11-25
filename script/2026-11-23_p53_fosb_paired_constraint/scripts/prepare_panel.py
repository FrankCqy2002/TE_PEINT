#!/usr/bin/env python3
"""Freeze sequence-controlled p53--FOSB interventions before neural scoring.

Only DNA, motif matrices, exposure labels and tree distances select the panel.
Every edited source is its matched reference target. Every FOSB-mutant target
must be scored using its own causal prefix, including the edited p53 context.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

from Bio import Phylo
import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SCANNER = ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py"
SPEC = importlib.util.spec_from_file_location("paired_constraint_scanner", SCANNER)
scanner_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scanner_module
SPEC.loader.exec_module(scanner_module)
DNA = "ACGT"


def digest(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def table(path, rows):
    if not rows:
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def edits_between(original, changed):
    assert len(original) == len(changed)
    return [dict(position=i, ref=a, alt=b) for i, (a, b) in enumerate(zip(original, changed)) if a != b]


def apply_edits(sequence, edits):
    result = list(sequence)
    assert len({e["position"] for e in edits}) == len(edits)
    for edit in edits:
        position = edit["position"]
        assert result[position] == edit["ref"] and edit["alt"] != edit["ref"]
        result[position] = edit["alt"]
    return "".join(result)


class UnrootedPathDistances:
    """Use a display root only to index undirected tree-path lengths."""

    def __init__(self, path, tips_path):
        tree = Phylo.read(path, "newick")
        self.parent, self.depth, self.tips = {}, {tree.root: 0.0}, {}
        stack = [tree.root]
        while stack:
            node = stack.pop()
            if not node.clades:
                self.tips[node.name] = node
            for child in node.clades:
                length = float(child.branch_length or 0)
                assert np.isfinite(length) and length >= 0
                self.parent[child] = node
                self.depth[child] = self.depth[node] + length
                stack.append(child)
        self.copy_tip = {r["copy_id"]: r["tip"] for r in scanner_module.tsv(tips_path)}
        self.paths = {}

    def ancestors(self, copy_id):
        if copy_id not in self.paths:
            node = self.tips[self.copy_tip[copy_id]]
            result = {node}
            while node in self.parent:
                node = self.parent[node]
                result.add(node)
            self.paths[copy_id] = result
        return self.paths[copy_id]

    def distance(self, left, right):
        common = self.ancestors(left) & self.ancestors(right)
        deepest = max(self.depth[n] for n in common)
        return max(0.0, self.depth[self.tips[self.copy_tip[left]]]
                   + self.depth[self.tips[self.copy_tip[right]]] - 2 * deepest)


class PairedPanelPreparer:
    """Construct complete matched designs, then select diverse backgrounds."""

    def __init__(self, config_path):
        self.config_path = config_path.resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.settings = self.config["panel"]
        self.output = ROOT / self.config["output"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.scanner = scanner_module.MotifScanner(ROOT / self.config["motif_models"])
        self.p53_name, self.fosb_name = self.settings["p53_model"], self.settings["focal_model"]
        self.p53 = self.scanner.models[self.p53_name]
        self.fosb = self.scanner.models[self.fosb_name]
        assert self.fosb["width"] == 11 and self.p53["width"] == 21
        assert self.settings["alternative_spacing_bp"] == [60, 90]
        self.records = list(map(json.loads, (ROOT / self.config["source_manifest"]).read_text().splitlines()))
        self.tree = UnrootedPathDistances(ROOT / self.config["tree"], ROOT / self.config["tree_tips"])
        self.feasibility = []

    @staticmethod
    def weights(model, strand):
        pwm = np.asarray(model["pwm"], dtype=np.float64)
        return pwm.T if strand == "+" else pwm[::-1, ::-1].T

    def score(self, sequence, hit, model):
        weights = self.weights(model, hit["strand"])
        return float(sum(weights[i, DNA.index(base)] for i, base in enumerate(sequence[hit["start"]:hit["end"]])))

    @staticmethod
    def swap(sequence, first, second, width):
        assert 0 <= first < first + width <= len(sequence)
        assert 0 <= second < second + width <= len(sequence)
        assert not overlaps((first, first + width), (second, second + width))
        result = list(sequence)
        result[first:first+width], result[second:second+width] = sequence[second:second+width], sequence[first:first+width]
        result = "".join(result)
        assert Counter(sequence) == Counter(result)
        return result

    def geometries(self, record, anchor, motif):
        sequence, width = record["source"], self.fosb["width"]
        origin = motif["start"]
        sign = 1 if anchor["strand"] == "+" else -1
        offset = self.fosb["center"] if sign == 1 else width - 1 - self.fosb["center"]
        protected_hits = self.scanner.scan(sequence, self.p53_name) + self.scanner.scan(sequence, self.fosb_name)
        protected = [(h["start"], h["end"]) for h in protected_hits]
        protected += [(max(0, anchor["start"]-20), min(len(sequence), anchor["end"]+20))]
        result = [dict(geometry="native", source=sequence, motif_start=origin,
                       motif_end=origin+width, spacing_bp=motif["spacing_bp"], swap_blocks=[])]
        for spacing in self.settings["alternative_spacing_bp"]:
            destination = anchor["center"] + sign * spacing - offset
            if not 0 <= destination <= len(sequence)-width:
                raise ValueError("alternative_spacing_outside_observed_segment")
            if overlaps((destination, destination+width), (anchor["start"], anchor["end"])):
                raise ValueError("alternative_spacing_overlaps_p53")
            if overlaps((origin, origin+width), (destination, destination+width)):
                raise ValueError("relocation_blocks_overlap")
            if any(overlaps((destination, destination+width), (h["start"], h["end"])) for h in protected_hits):
                raise ValueError("relocation_destination_overlaps_native_p53_or_FOSB_hit")
            moved = self.swap(sequence, origin, destination, width)
            if moved == sequence:
                raise ValueError("relocation_swaps_identical_words")
            assert moved[anchor["start"]:anchor["end"]] == sequence[anchor["start"]:anchor["end"]]
            assert moved[destination:destination+width] == sequence[origin:origin+width]
            result.append(dict(geometry=f"move_{spacing}", source=moved, motif_start=destination,
                               motif_end=destination+width, spacing_bp=spacing,
                               swap_blocks=[[origin, origin+width], [destination, destination+width]]))
            sham = None
            translations = sorted(range(-len(sequence), len(sequence)+1), key=lambda x: (abs(x), x))
            for translation in translations:
                if not translation:
                    continue
                left, right = origin+translation, destination+translation
                intervals = [(left, left+width), (right, right+width)]
                if not all(0 <= start < end <= len(sequence) for start, end in intervals):
                    continue
                if any(overlaps(interval, hit) for interval in intervals for hit in protected):
                    continue
                candidate = self.swap(sequence, left, right, width)
                if candidate == sequence:
                    continue
                sham = dict(geometry=f"sham_{spacing}", source=candidate, motif_start=origin,
                            motif_end=origin+width, spacing_bp=motif["spacing_bp"],
                            swap_blocks=[list(i) for i in intervals], translation_from_relocation=translation)
                break
            if sham is None:
                raise ValueError("no_matched_background_swap_sham")
            result.append(sham)
        return sorted(result, key=lambda g: self.settings["geometries"].index(g["geometry"])), protected

    def off_designs(self, geometries, anchor):
        """Enumerate minimum-size edits with exact additive PWM score checks.

        Every strand/window overlapping the selected p53 footprint must become
        subthreshold in every geometry. Additive PWM changes are vectorized;
        the selected designs are independently rescanned using MotifScanner.
        """
        sequence = geometries[0]["source"]
        width = self.p53["width"]
        windows = [(start, strand) for start in range(max(0, anchor["start"]-width+1),
                   min(len(sequence)-width, anchor["end"]-1)+1) for strand in ("+", "-")]
        oriented = {strand: self.weights(self.p53, strand) for strand in ("+", "-")}
        baseline = np.asarray([[sum(oriented[strand][i, DNA.index(g["source"][start+i])]
                        for i in range(width)) for start, strand in windows] for g in geometries]).max(axis=0)
        options = []
        for position in range(anchor["start"], anchor["end"]):
            ref = sequence[position]
            for alt in DNA:
                if alt != ref:
                    options.append(dict(position=position, ref=ref, alt=alt))
        delta = np.asarray([[oriented[strand][edit["position"]-start, DNA.index(edit["alt"])]
                             - oriented[strand][edit["position"]-start, DNA.index(edit["ref"])]
                             if start <= edit["position"] < start+width else 0.0
                             for start, strand in windows] for edit in options])
        anchor_column = windows.index((anchor["start"], anchor["strand"]))
        for count in range(1, self.settings["p53_off_maximum_snps"]+1):
            sets = np.asarray([tuple(3*p+a for p, a in zip(positions, alternatives))
                               for positions in itertools.combinations(range(width), count)
                               for alternatives in itertools.product(range(3), repeat=count)], dtype=np.int64)
            totals = baseline[None] + delta[sets].sum(axis=1)
            eligible = np.flatnonzero((totals <= float(self.p53["threshold"])).all(axis=1))
            if len(eligible) < 2:
                continue
            ranked = sorted(eligible, key=lambda i: (float(totals[i, anchor_column]), tuple(sets[i])))
            chosen = [[copy.deepcopy(options[j]) for j in sets[i]] for i in ranked[:2]]
            for edits in chosen:
                for geometry in geometries:
                    edited = apply_edits(geometry["source"], edits)
                    hits = self.scanner.scan(edited, self.p53_name)
                    assert not any(overlaps((h["start"], h["end"]), (anchor["start"], anchor["end"])) for h in hits)
            return chosen, count
        raise ValueError("no_two_p53_off_designs_with_at_most_three_SNPs")

    def sham_edits(self, geometries, anchor, protected, off_designs):
        """Match directed substitutions outside every design's edited blocks."""
        sequence = geometries[0]["source"]
        excluded = list(protected)
        for geometry in geometries:
            excluded.extend(map(tuple, geometry["swap_blocks"]))
            excluded.append((geometry["motif_start"], geometry["motif_end"]))
        chosen, globally_used = [], set()
        for off in off_designs:
            edits = []
            for edit in off:
                candidates = [i for i, base in enumerate(sequence) if base == edit["ref"]
                              and i not in globally_used
                              and not any(start <= i < end for start, end in excluded)
                              and all(g["source"][i] == base for g in geometries)]
                if not candidates:
                    raise ValueError("no_substitution_matched_p53_background_sham")
                position = min(candidates, key=lambda i: (abs(i-anchor["center"]), i))
                globally_used.add(position)
                edits.append(dict(position=position, ref=edit["ref"], alt=edit["alt"]))
            chosen.append(edits)
        return chosen

    def design(self, record):
        focals = sorted([f for f in record["features"] if f["role"] == "focal"],
                        key=lambda f: (int(f["anchor_id"].split("_")[1]), f["start"], f["strand"]))
        motif = focals[0]
        anchor = next(a for a in record["source_p53_anchors"] if a["anchor_id"] == motif["anchor_id"])
        assert anchor["strand"] == motif["strand"] and 34 <= motif["spacing_bp"] <= 38
        geometries, protected = self.geometries(record, anchor, motif)
        off, count = self.off_designs(geometries, anchor)
        shams = self.sham_edits(geometries, anchor, protected, off)
        states = {"on": [], "off1": off[0], "off2": off[1], "sham1": shams[0], "sham2": shams[1]}
        contexts = []
        weights = self.weights(self.fosb, motif["strand"])
        word = record["source"][motif["start"]:motif["end"]]
        for geometry in geometries:
            for state in self.settings["p53_states"]:
                source = apply_edits(geometry["source"], states[state])
                start, end = geometry["motif_start"], geometry["motif_end"]
                assert source[start:end] == word
                mutations = []
                for relative, ref in enumerate(word):
                    for alt in DNA:
                        if alt == ref:
                            continue
                        delta = float(weights[relative, DNA.index(alt)] - weights[relative, DNA.index(ref)])
                        mutations.append(dict(mutation_id=f"m{relative:02d}_{ref}{alt}", position=start+relative,
                            relative_position=relative, ref=ref, alt=alt, pwm_delta=delta,
                            mutation_class="weakening" if delta < 0 else "strengthening" if delta > 0 else "preserving"))
                p53_score = self.score(source, anchor, self.p53)
                assert (p53_score <= self.p53["threshold"]) == state.startswith("off")
                p53_hits = self.scanner.scan(source, self.p53_name)
                fosb_hits = self.scanner.scan(source, self.fosb_name)
                contexts.append(dict(geometry, source=source, context_id=f"{geometry['geometry']}__{state}",
                    p53_state=state, p53_score=p53_score, p53_edits=states[state],
                    geometry_edits=edits_between(record["source"], geometry["source"]),
                    all_edits=edits_between(record["source"], source), mutations=mutations,
                    sequence_sha256=digest(source), reference_target_sha256=digest(source),
                    reference_target_policy="identical_to_edited_source_use_each_candidate_own_prefix",
                    total_p53_hits=len(p53_hits), total_fosb_hits=len(fosb_hits),
                    overlapping_p53_hits=sum(overlaps((h["start"],h["end"]), (anchor["start"],anchor["end"])) for h in p53_hits),
                    focal_word=word, focal_strand=motif["strand"],
                    focal_pwm_score=self.score(source, dict(motif,start=start,end=end), self.fosb)))
        result = copy.deepcopy(record)
        result.update(source_p53=anchor, selected_fosb=motif, contexts=contexts,
                      p53_off_snp_count=count, unique_context_sources=len({c["source"] for c in contexts}))
        self.validate(result)
        return result

    def validate(self, record):
        contexts = record["contexts"]
        assert len(contexts) == 25 and len({c["context_id"] for c in contexts}) == 25
        original, anchor = record["source"], record["source_p53"]
        first_mutations = [(m["mutation_id"], m["ref"], m["alt"], m["pwm_delta"], m["mutation_class"])
                           for m in contexts[0]["mutations"]]
        for context in contexts:
            assert len(context["source"]) == len(original) and len(context["mutations"]) == 33
            assert [(m["mutation_id"], m["ref"], m["alt"], m["pwm_delta"], m["mutation_class"])
                    for m in context["mutations"]] == first_mutations
            assert apply_edits(original, context["all_edits"]) == context["source"]
            assert len({m["mutation_id"] for m in context["mutations"]}) == 33
            for mutation in context["mutations"]:
                candidate = apply_edits(context["source"], [mutation])
                assert sum(a != b for a,b in zip(candidate,context["source"])) == 1
            if context["p53_state"].startswith("off"):
                assert context["overlapping_p53_hits"] == 0
            else:
                assert context["source"][anchor["start"]:anchor["end"]] == original[anchor["start"]:anchor["end"]]

    def run(self):
        started = time.monotonic()
        candidates, selected, used_groups = [], [], set()
        # Resolve eligibility before score-independent tree sampling. Keep a
        # smaller unmatched-only panel rather than supplement training copies.
        # Exposure is an audit, not a claim of independent ancestry.
        assert self.settings["training_exposed_supplement"] is False
        for tier in ("unmatched",):
            records = [r for r in self.records if (r["exposure_stratum"] == "training_exposed") == (tier == "training_exposed")]
            records.sort(key=lambda r: r["sequence_sha256"])
            for i, record in enumerate(records, 1):
                if record["aggregation_group"] in used_groups:
                    continue
                try:
                    candidate = self.design(record)
                    candidates.append(candidate)
                    reason = "eligible"
                except ValueError as error:
                    reason = str(error)
                self.feasibility.append(dict(sample_id=record["sample_id"], source_id=record["source_id"],
                    exposure_stratum=record["exposure_stratum"], aggregation_group=record["aggregation_group"], reason=reason))
                if i % 100 == 0:
                    print(json.dumps(dict(event="design_feasibility", tier=tier, examined=i,
                        eligible=sum(r["reason"] == "eligible" for r in self.feasibility))), flush=True)
            available = [c for c in candidates if c["aggregation_group"] not in used_groups]
            while available and len(selected) < self.settings["maximum_backgrounds"]:
                if selected:
                    def criterion(c):
                        nearest = min(self.tree.distance(c["source_id"], s["source_id"]) for s in selected)
                        return (-nearest, c["sequence_sha256"])
                    chosen = min(available, key=criterion)
                    minimum_distance = -criterion(chosen)[0]
                else:
                    chosen = min(available, key=lambda c: c["sequence_sha256"])
                    minimum_distance = None
                chosen.update(panel_id=f"background_{len(selected)+1:02d}",
                              selection_minimum_tree_distance_to_previous=minimum_distance,
                              selection_tier=tier, tree_tip=self.tree.copy_tip[chosen["source_id"]])
                selected.append(chosen)
                used_groups.add(chosen["aggregation_group"])
                available = [c for c in available if c["aggregation_group"] not in used_groups]
            if len(selected) >= self.settings["maximum_backgrounds"]:
                break
        if not selected:
            table(self.output/"design_feasibility.tsv", self.feasibility)
            raise RuntimeError("No complete matched design; inspect feasibility, do not relax silently")
        path = ROOT / self.config["selection"]
        encoded = "".join(json.dumps(record, sort_keys=True)+"\n" for record in selected)
        if path.exists() and path.read_text() != encoded:
            raise RuntimeError("Existing frozen panel differs; do not overwrite a scored design")
        path.write_text(encoded)
        fasta, rows, panel_rows = [], [], []
        for record in selected:
            panel_rows.append(dict(panel_id=record["panel_id"], sample_id=record["sample_id"], source_id=record["source_id"],
                source_species=record["source_species"], source_subfamily=record["source_subfamily"],
                exposure_stratum=record["exposure_stratum"], aggregation_group=record["aggregation_group"],
                length=len(record["source"]), native_spacing=record["selected_fosb"]["spacing_bp"],
                original_p53_score=record["source_p53"]["score"], original_fosb_score=record["selected_fosb"]["score"],
                tree_tip=record["tree_tip"], selection_minimum_tree_distance_to_previous=record["selection_minimum_tree_distance_to_previous"],
                p53_off_snp_count=record["p53_off_snp_count"]))
            for context in record["contexts"]:
                fasta.append(f">{record['panel_id']}|{context['context_id']}\n{context['source']}\n")
                rows.append(dict(panel_id=record["panel_id"], sample_id=record["sample_id"], context_id=context["context_id"],
                    geometry=context["geometry"], p53_state=context["p53_state"], spacing_bp=context["spacing_bp"],
                    motif_start=context["motif_start"], motif_end=context["motif_end"], p53_score=context["p53_score"],
                    focal_word=context["focal_word"], total_p53_hits=context["total_p53_hits"], total_fosb_hits=context["total_fosb_hits"],
                    overlapping_p53_hits=context["overlapping_p53_hits"], changed_positions=len(context["all_edits"]),
                    geometry_edits=json.dumps(context["geometry_edits"]), p53_edits=json.dumps(context["p53_edits"]),
                    sequence_sha256=context["sequence_sha256"]))
        (self.output/"context_sources.fa").write_text("".join(fasta))
        table(self.output/"selected_backgrounds.tsv", panel_rows)
        table(self.output/"context_designs.tsv", rows)
        table(self.output/"design_feasibility.tsv", self.feasibility)
        distance_rows = [dict(left=a["panel_id"],right=b["panel_id"],tree_distance=self.tree.distance(a["source_id"],b["source_id"]))
                         for i,a in enumerate(selected) for b in selected[i+1:]]
        table(self.output/"selected_tree_distances.tsv", distance_rows)
        inputs = [self.config_path, Path(__file__), SCANNER, *[ROOT/self.config[k]
                  for k in ("source_manifest","motif_models","tree","tree_tips")]]
        receipt = dict(status="frozen_before_neural_inference", schema=self.config["schema"],
            prepared_utc=datetime.now(timezone.utc).isoformat(), settings=self.config,
            software=dict(python=platform.python_version(),numpy=np.__version__),
            input_sha256={str(p.relative_to(ROOT)):scanner_module.sha256(p) for p in inputs},
            output_sha256={p.name:scanner_module.sha256(p) for p in [path,self.output/"context_sources.fa",self.output/"context_designs.tsv",self.output/"selected_backgrounds.tsv",self.output/"design_feasibility.tsv",self.output/"selected_tree_distances.tsv"]},
            selected_backgrounds=len(selected), selected_groups=len(used_groups), contexts=len(rows),
            candidate_targets_per_context=34, target_distance_evaluations=len(rows)*34*len(self.config["distances"]["values"]),
            exposure_counts=dict(Counter(r["exposure_stratum"] for r in selected)),
            species_counts=dict(Counter(r["source_species"] for r in selected)),
            subfamily_counts=dict(Counter(r["source_subfamily"] for r in selected)),
            feasibility_counts=dict(Counter(r["reason"] for r in self.feasibility)),
            mutation_classes_selected=dict(Counter(m["mutation_class"] for r in selected for m in r["contexts"][0]["mutations"])),
            wall_seconds=time.monotonic()-started,
            limitations=["Selected groups are not proven independent evolutionary replicates.",
                "Exact-training-unmatched does not mean phylogenetically independent of training.",
                "Spacing relocation changes local context; matched shams are not biologically neutral.",
                "Other distant p53 and FOSB hits can remain; only the selected p53 footprint and overlapping hits are disrupted.",
                "Off1 and off2 can share edited positions; their exact changes are recorded."])
        write_json(self.output/"design_receipt.json",receipt)
        print(json.dumps({k:receipt[k] for k in ("status","selected_backgrounds","contexts","exposure_counts","feasibility_counts","target_distance_evaluations","wall_seconds")}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config/pilot.yaml")
    PairedPanelPreparer(parser.parse_args().config).run()
