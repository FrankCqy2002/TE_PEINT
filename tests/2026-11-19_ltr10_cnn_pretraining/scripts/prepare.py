"""Document the source-only pretraining view without changing shared datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch
import yaml

from dataset import EXPERIMENT, REPO, FrozenRegionPairs, PretrainingSources, sha256


class PretrainingPreparation:
    """Write identities/counts/hashes, never raw DNA, training runs, or test scores."""

    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())

    def run(self):
        model = self.config["model"]
        if (model["vocabulary"] != ["A", "C", "G", "T", "END", "PAD", "START", "MASK"]
                or not model["source_boundary_tokens"] or not model["source_boundary_supervision"]):
            raise ValueError("Pretraining must include the agreed visible, supervised START/END tokens")
        data = FrozenRegionPairs(self.config)
        sources = PretrainingSources(data, self.config)
        output = REPO / self.config["paths"]["results"]
        output.mkdir(parents=True, exist_ok=True)
        exclusions_path = output / "pretraining_validation_exclusions.tsv"
        fields = ["validation_row_index", "source_id", "source_start", "source_end", "source_length",
                  "sequence_sha256", "exclusion_reason", "matching_training_source_rows", "first_matching_training_source_row"]
        with exclusions_path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(sources.exclusions)
        collator = sources.collator("validation")
        mask_records = []
        for item in sources.folds["validation"].items:
            hidden = collator.mask_for(item)
            mask_records.append({"validation_row_index": item.original_row_index, "source_id": item.copy_id,
                                 "source_length": len(item.sequence), "masked_bases": int(hidden.sum()),
                                 "mask_sha256": hashlib.sha256(hidden.numpy().tobytes()).hexdigest()})
        # Constructing fixed validation masks must not consume global RNG state;
        # the mask itself is keyed by identity, not item position or batch shape.
        test_items = sources.folds["validation"].items[:3]
        before_rng = torch.random.get_rng_state()
        combined = collator(test_items)
        reversed_batch = collator(list(reversed(test_items)))
        assert torch.equal(before_rng, torch.random.get_rng_state())
        assert set(combined) == {"source", "hidden"} and combined["hidden"].dtype == torch.bool
        for i, item in enumerate(test_items):
            length = len(item.sequence)
            assert torch.equal(combined["hidden"][i, :length], reversed_batch["hidden"][-i - 1, :length])
            assert torch.equal(combined["hidden"][i, :length], collator([item])["hidden"][0])
        data.verify_unchanged()
        sources.verify_unchanged()
        report = {
            "status": "prepared_no_training", "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": [sys.executable, str(Path(__file__).resolve()), "--config", str(self.config_path)],
            "software": {"python": platform.python_version(), "torch": torch.__version__, "pyyaml": yaml.__version__},
            "pretraining_corpus": "original_training_source_intervals_only",
            "training_source_rows": len(sources.folds["train"]),
            "training_distinct_DNA": sources.training_distinct_DNA,
            "training_source_bases": sum(len(e.sequence) for e in sources.folds["train"].items),
            "native_vocabulary": model["vocabulary"],
            "model_source_layout": "START + cropped observed DNA + END + batch PAD",
            "source_boundary_tokens_added_by": "model_source_layout_not_dataset_cropping",
            "boundary_tokens_visible_and_supervised": True,
            "random_masking_applies_to": "DNA_only_never_START_END_or_PAD",
            "training_boundary_labels_per_epoch": 2 * len(sources.folds["train"]),
            "training_duplicates_retained": True,
            "training_target_role_included": False,
            "pretraining_validation_original_rows": sources.phase2_validation_rows,
            "pretraining_validation_excluded_rows": len(sources.exclusions),
            "pretraining_validation_exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in sources.exclusions)),
            "pretraining_validation_rows": len(sources.folds["validation"]),
            "pretraining_validation_distinct_DNA": len({e.sequence for e in sources.folds["validation"].items}),
            "pretraining_validation_source_bases": sum(len(e.sequence) for e in sources.folds["validation"].items),
            "phase2_validation_rows_unchanged": sources.phase2_validation_rows,
            "validation_mask_probability": self.config["pretraining"]["mask_probability"],
            "validation_mask_seed": self.config["pretraining"]["validation_mask_seed"],
            "validation_mask_identity": "SHA256(JSON(seed,copy_id,source_start,source_end,sequence_SHA256)); first eight digest bytes seed a local CPU torch.Generator",
            "validation_masks_independent_of_batch_order_and_padding": True,
            "validation_masked_bases": sum(r["masked_bases"] for r in mask_records),
            "validation_boundary_labels": 2 * len(sources.folds["validation"]),
            "pretraining_loss_denominator_per_source": "masked_DNA_count_plus_two_boundary_tokens",
            "checkpoint_metric_denominator": "masked_DNA_only_boundary_losses_excluded",
            "fixed_validation_masks": mask_records,
            "pretraining_loader_fields": ["source", "hidden"],
            "test_sequences_used_for_pretraining_or_checkpoint_selection": False,
            "test_fold_use": "shared frozen reader verifies manifest hashes, row integrity and sequence-ID separation; no test DNA enters pretraining corpus selection, learning or checkpoint selection",
            "shared_dataset_files_modified": False, "training_started": False, "wandb_contacted": False,
            "input_hashes": sources.input_hashes,
            "source_hashes": {str(p.relative_to(REPO)): sha256(p) for p in
                              [self.config_path, Path(__file__).resolve(), Path(__file__).with_name("dataset.py").resolve()]},
            "output_hashes": {str(exclusions_path.relative_to(REPO)): sha256(exclusions_path)},
        }
        result = output / "preparation.json"
        temporary = result.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(result)
        print(json.dumps({key: report[key] for key in ["status", "training_source_rows", "training_distinct_DNA",
                         "pretraining_validation_excluded_rows", "pretraining_validation_rows", "validation_masked_bases",
                         "phase2_validation_rows_unchanged"]}, indent=2))
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    PretrainingPreparation(parser.parse_args().config).run()
