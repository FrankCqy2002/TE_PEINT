"""Diagnose batch-dependent floating-point error before accepting pilot maps."""
from pathlib import Path
import json
import time

import torch
import yaml

from run_pilot import EXPERIMENT, REPO, FrozenEvolutionPredictor, write_json


def main():
    settings = yaml.safe_load((EXPERIMENT / "config/pilot.yaml").read_text())
    # The accepted pilot may use float64; this diagnostic explicitly starts
    # with float32 so its mode labels remain correct on future reruns.
    settings["inference"]["precision"] = "float32"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = FrozenEvolutionPredictor(settings)
    records = [json.loads(line) for line in (REPO / settings["selection"]).read_text().splitlines()]
    results = []
    for backend in ("default_float32", "math_float32", "math_float64"):
        if backend.startswith("math"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        if backend.endswith("float64"):
            predictor.model.double()
        for ordinal, record in enumerate(records):
            start = time.monotonic()
            original = predictor.tokens(record["source"])
            chosen = [0, len(original) // 2, record["source_p53"]["start"],
                      record["source_p53"]["end"] - 1, len(original) - 1]
            variants = original[None].repeat(16, 1)
            for i in range(16):
                position = chosen[i % len(chosen)]
                variants[i, position] = (variants[i, position] + 1) % 4
            batched = predictor.predict(variants, record["target"], record["distance"])
            single = torch.cat([predictor.predict(v[None], record["target"], record["distance"]) for v in variants[:5]])
            result = {"backend": backend, "pair": ordinal + 1,
                      "maximum_probability_difference": float((batched[:5].exp() - single.exp()).abs().max()),
                      "maximum_log_probability_difference": float((batched[:5] - single).abs().max()),
                      "seconds": time.monotonic() - start}
            results.append(result)
            print(json.dumps(result), flush=True)
            write_json(EXPERIMENT / "results/precision_checks.json", results)


if __name__ == "__main__":
    main()
