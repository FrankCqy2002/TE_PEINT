"""Online-logged CPU overfit check on explicitly synthetic indel-bearing strings."""

from pathlib import Path
import sys
import json
import random
import time
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import WorkflowConfig, write_json
from model.conditional import (
    ConditionalSequenceModel,
    DNATokenizer,
    conditional_nll,
    EOS,
    BOS,
)
from training import Trainer


class SyntheticSmoke:
    def run(self):
        config = WorkflowConfig(ROOT / "config/benchmark.yaml")
        settings = yaml.safe_load((ROOT / "config/smoke.yaml").read_text())
        tracker = Trainer(config).tracker
        tracker.require_verified()
        rng = random.Random(settings["seed"])
        torch.manual_seed(settings["seed"])
        torch.set_num_threads(settings["cpu_threads"])
        tokenizer = DNATokenizer()
        sources = ["".join(rng.choices("ACGT", k=28)) for _ in range(4)]
        targets = [x[:10] + "GG" + x[10:20] + x[21:] for x in sources]
        source = torch.tensor([tokenizer.encode(x) for x in sources])
        target = torch.tensor([tokenizer.encode(y) + [EOS] for y in targets])
        decoder = torch.tensor([[BOS] + tokenizer.encode(y) for y in targets])
        distance = torch.tensor([0.1] * 4)
        model = ConditionalSequenceModel(config.values["model"], False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])

        def loss():
            nll, _, bases = conditional_nll(model(source, decoder, distance), target)
            return (nll / bases).mean()

        model.eval()
        initial = float(loss().detach())
        start = time.monotonic()
        tracker.start(
            "synthetic-software-smoke",
            dict(**settings, fixture_only=True, device="cpu"),
        )
        try:
            for step in range(settings["steps"]):
                model.train()
                optimizer.zero_grad()
                value = loss()
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tracker.log({"synthetic/loss": float(value.detach())}, step)
            model.eval()
            final = float(loss().detach())
            result = dict(
                status="passed"
                if initial - final >= settings["minimum_loss_drop"]
                else "failed",
                fixture_only=True,
                biological_benchmark=False,
                initial_nll_nats_per_base=initial,
                final_nll_nats_per_base=final,
                steps=settings["steps"],
                device="cpu",
                runtime_seconds=time.monotonic() - start,
                run_url=tracker.run.url,
            )
            write_json(ROOT / "results/software_smoke.json", result)
            if result["status"] != "passed":
                raise RuntimeError("Synthetic conditional task failed to learn")
            print(json.dumps(result, indent=2))
        finally:
            tracker.finish()


if __name__ == "__main__":
    SyntheticSmoke().run()
