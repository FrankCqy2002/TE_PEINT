#!/usr/bin/env python3
"""Config-driven LTR10 workflow. All expensive and scientific stages are explicit."""

from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import WorkflowConfig, write_json  # noqa: E402


class WorkflowCLI:
    def run(self):
        started = time.time()
        receipt = {"arguments": sys.argv[1:], "started_unix": started}
        try:
            self.dispatch()
            receipt["status"] = "completed"
        except Exception as exc:
            receipt.update(
                status="failed", error_type=type(exc).__name__, reason=str(exc)
            )
            raise
        finally:
            receipt["elapsed_seconds"] = time.time() - started
            path = ROOT / "results/stage_history.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as handle:
                handle.write(json.dumps(receipt) + "\n")

    def dispatch(self):
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument(
            "stage",
            choices=[
                "prepare",
                "curate",
                "review-boundaries",
                "split",
                "tree",
                "pairs",
                "cache-features",
                "audit",
                "wandb-check",
                "settings",
                "train",
                "baseline",
                "benchmark",
                "distance-check",
            ],
        )
        p.add_argument("--config", type=Path, default=ROOT / "config/benchmark.yaml")
        p.add_argument("--model", choices=["M1", "M2", "M3"], default="M3")
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--pilot", action="store_true")
        p.add_argument(
            "--groups-per-family",
            type=int,
            default=12,
            help="Boundary-review limit; 0 means all eligible loci",
        )
        args = p.parse_args()
        config = WorkflowConfig(args.config)
        if args.stage == "curate":
            from curation import NineSpeciesCurator

            result = NineSpeciesCurator(config).run()
        elif args.stage == "prepare":
            if config.values.get("schema_version") == 3:
                from curation import NineSpeciesCurator

                result = NineSpeciesCurator(config).run()
            else:
                from preparation import DataPreparer

                result = DataPreparer(config).run()
        elif args.stage == "review-boundaries":
            from boundaries import AutomatedBoundaryReview

            result = AutomatedBoundaryReview(config).run(args.groups_per_family)
        elif args.stage == "split":
            if config.values.get("schema_version") == 3:
                from phylogeny_v3 import RelatednessSplitter

                print(json.dumps(RelatednessSplitter(config).run(), indent=2))
                return
            from grouping import GroupedSplitter

            result = {
                "split_rows": len(
                    GroupedSplitter(config.values["split"]).run(config.output)
                )
            }
        elif args.stage == "tree":
            if config.values.get("schema_version") == 3:
                from phylogeny_v3 import FamilyTreeBuilder

                print(json.dumps(FamilyTreeBuilder(config).run(), indent=2))
                return
            from grouping import TreeBuilder

            result = TreeBuilder(config).run()
        elif args.stage == "pairs":
            if config.values.get("schema_version") == 3:
                from phylogeny_v3 import FamilyPairBuilder

                print(json.dumps(FamilyPairBuilder(config).run(), indent=2))
                return
            from grouping import PairBuilder

            result = PairBuilder(config).run()
        elif args.stage == "cache-features":
            if config.values.get("schema_version") == 3:
                from convolution_features import ConvolutionFeatureCache

                print(json.dumps(ConvolutionFeatureCache(config).run(), indent=2))
                return
            from features import FeatureCache

            result = FeatureCache(config).run()
        elif args.stage == "audit":
            from audits import DatasetAuditor

            result = DatasetAuditor(config).run()
        elif args.stage == "wandb-check":
            from training import Trainer

            result = Trainer(config).tracker.preflight()
            if not result["online_verified"]:
                raise RuntimeError(result.get("reason", "Online W&B check failed"))
        elif args.stage == "settings":
            from training import Trainer

            result = Trainer(config).settings_report(args.model, args.seed, args.pilot)
            write_json(ROOT / "results" / f"{args.model}_settings.json", result)
        elif args.stage == "train":
            from training import Trainer

            if not args.pilot:
                pilot = (
                    config.path_for("checkpoints")
                    / f"{args.model}_seed{config.values['train']['seeds'][0]}_pilot/result.json"
                )
                if (
                    not pilot.exists()
                    or json.loads(pilot.read_text()).get("status") != "passed"
                ):
                    raise RuntimeError(
                        "Run and inspect the model pilot/settings before full training"
                    )
            result = Trainer(config).run(args.model, args.seed, args.pilot)
        elif args.stage == "baseline":
            from benchmarking import BenchmarkRunner

            result = BenchmarkRunner(config).fit_baseline(
                max_pairs=32 if args.pilot else 256, pilot=args.pilot
            )
        elif args.stage == "benchmark":
            from benchmarking import BenchmarkRunner

            result = BenchmarkRunner(config).run()
        elif args.stage == "distance-check":
            from benchmarking import BenchmarkRunner

            result = BenchmarkRunner(config).recheck_distance_shuffle()
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    WorkflowCLI().run()
