#!/usr/bin/env python3
"""Flag collateral p53/FOSB motif changes without reading any neural scores.

This post-design QC never alters the frozen panel or its primary comparisons.
It defines a descriptive sensitivity subset from DNA/PWM annotations alone.
Scanning is a scalar implementation independent of the panel's vector scanner.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DNA = "ACGT"
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ScalarMotifAudit:
    """Independently score every complete window and both motif orientations."""

    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.manifest = ROOT / self.config["selection"]
        self.motifs_path = ROOT / self.config["motif_models"]
        self.records = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        self.models = json.loads(self.motifs_path.read_text())
        self.names = [self.config["panel"]["p53_model"], self.config["panel"]["focal_model"]]
        self.cache = {}

    def score(self, sequence, name, start, strand):
        model = self.models[name]
        word = sequence[start:start+model["width"]]
        if strand == "-":
            word = word.translate(COMPLEMENT)[::-1]
        return sum(float(model["pwm"][DNA.index(letter)][position]) for position, letter in enumerate(word))

    def scan(self, sequence, name):
        key = (sequence, name)
        if key not in self.cache:
            if not sequence or set(sequence) - set(DNA):
                raise ValueError("Expected complete observed A/C/G/T sequence")
            model, hits = self.models[name], {}
            for start in range(len(sequence)-model["width"]+1):
                for strand in ("+", "-"):
                    score = self.score(sequence, name, start, strand)
                    if score > float(model["threshold"]):
                        hits[(start, start+model["width"], strand)] = score
            self.cache[key] = hits
        return self.cache[key]

    def compare(self, record, context, reference, comparison_type):
        events = []
        for name in self.names:
            before = self.scan(reference["source"], name)
            after = self.scan(context["source"], name)
            for action, identities in (("lost", set(before)-set(after)), ("added", set(after)-set(before))):
                for start, end, strand in sorted(identities):
                    expected, reason = False, "collateral_threshold_crossing"
                    # Only the exact intended FOSB word calls are exempt during
                    # movement; overlapping alternative calls remain collateral.
                    if (comparison_type == "geometry" and context["geometry"].startswith("move_")
                            and name == self.names[1]):
                        hit = reference if action == "lost" else context
                        if (start, end, strand) == (hit["motif_start"], hit["motif_end"], hit["focal_strand"]):
                            expected, reason = True, "intended_exact_FOSB_relocation"
                    # Turning the selected p53 footprint off deliberately
                    # removes every overlapping p53 call, on either strand.
                    # No FOSB call removal is exempted for a p53 edit.
                    if (comparison_type == "p53_state" and context["p53_state"].startswith("off")
                            and name == self.names[0] and action == "lost"):
                        anchor = record["source_p53"]
                        if start < anchor["end"] and anchor["start"] < end:
                            expected, reason = True, "intended_overlapping_selected_p53_footprint_loss"
                    events.append(dict(panel_id=record["panel_id"], sample_id=record["sample_id"],
                        comparison_type=comparison_type, context_id=context["context_id"],
                        reference_context_id=reference["context_id"], motif_model=name,
                        action=action, start=start, end=end, strand=strand,
                        before_score=self.score(reference["source"], name, start, strand),
                        after_score=self.score(context["source"], name, start, strand),
                        threshold=float(self.models[name]["threshold"]), expected=expected, reason=reason))
        return events

    def run(self):
        events, comparisons = [], 0
        for record in self.records:
            by_id = {context["context_id"]: context for context in record["contexts"]}
            for context in record["contexts"]:
                if context["p53_state"] == "on":
                    reference, kind = by_id["native__on"], "geometry"
                else:
                    reference, kind = by_id[context["geometry"]+"__on"], "p53_state"
                events.extend(self.compare(record, context, reference, kind))
                comparisons += 1
        collateral = [event for event in events if not event["expected"]]
        flagged = {event["panel_id"] for event in collateral}
        clean = [record["panel_id"] for record in self.records if record["panel_id"] not in flagged]
        output = ROOT / self.config["output"]
        table_path = output / "collateral_motif_audit.tsv"
        with table_path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(events[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(events)
        receipt = dict(status="completed", audit_utc=datetime.now(timezone.utc).isoformat(),
            panel_manifest_sha256=sha256(self.manifest), motif_models_sha256=sha256(self.motifs_path),
            script_sha256=sha256(__file__), config_sha256=sha256(self.config_path),
            table_sha256=sha256(table_path), comparisons_evaluated=comparisons,
            total_threshold_crossing_events=len(events), collateral_threshold_crossing_events=len(collateral),
            backgrounds_without_collateral_threshold_crossings=clean, flagged_backgrounds=sorted(flagged),
            collateral_events=collateral,
            rules=[
                "Compare each geometry/on context with native/on; compare every other p53 state with its own geometry/on.",
                "Hits are exact model/start/end/strand identities passing the existing strict greater-than PWM threshold.",
                "Exempt only exact original-lost and relocated-added focal FOSB hits during geometry relocation.",
                "Exempt only lost p53 hits overlapping the selected p53 footprint during a p53 off intervention.",
                "Every other p53 or FOSB hit gain or loss is collateral, including FOSB loss inside the p53 footprint.",
                "A background is in the clean sensitivity subset only if all its contexts have zero collateral events.",
                "Audit reads only frozen manifest/config/PWM files; no neural scores or plots are read.",
                "Keep the original six-background analysis intact; use this subset only as a descriptive sensitivity check."],
            limitations=[
                "PWM threshold crossings are annotations, not experimentally established binding.",
                "No threshold crossing does not mean unchanged motif score or unchanged other TF motifs.",
                "Unchanged shared ancestry and edited local contexts still limit biological inference."])
        (output/"collateral_motif_audit.json").write_text(json.dumps(receipt, indent=2)+"\n")
        print(json.dumps({key: receipt[key] for key in ("status", "collateral_threshold_crossing_events",
            "backgrounds_without_collateral_threshold_crossings", "flagged_backgrounds")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config/pilot.yaml")
    ScalarMotifAudit(parser.parse_args().config).run()
