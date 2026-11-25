"""Isolate batch-shape and attention-backend effects on the longest test pairs."""
from __future__ import annotations

import json
import torch
from benchmark import Benchmark, CachedPairScorer, HERE, END


@torch.inference_mode()
def main():
    bench = Benchmark(HERE/'config/benchmark.yaml')
    pairs = [bench.pairs[i] for ix in bench.cherries[-2:] for i in ix]
    results = []
    predictions = {}
    for name in ('float32_default','float32_math','float64_math'):
        if name.endswith('math'):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        bench.predictor.model.to(dtype=torch.float64 if name.startswith('float64') else torch.float32)
        scorer = CachedPairScorer(bench.predictor,pairs)
        distances = [p.distance for p in pairs]
        batched = scorer.log_probabilities(distances).cpu()
        predictions[name] = batched.double()
        for i,p in enumerate(pairs):
            single = bench.predictor.predict(bench.predictor.tokens(p.source)[None],p.target,p.distance)[0]
            q = batched[i,:len(p.target)+1]
            labels = scorer.labels[i,:len(p.target)+1].cpu()
            ix = torch.arange(len(labels))
            results.append(dict(backend=name,pair_id=p.pair_id,direction=p.direction,
                source_length=len(p.source),target_length=len(p.target),
                max_probability_difference=float((q.exp()-single.exp()).abs().max()),
                sequence_nll_difference=float((q[ix,labels].double()-single[ix,labels].double()).sum().abs())))
    reference = predictions['float64_math']
    comparisons = []
    for name,q in predictions.items():
        for i,p in enumerate(pairs):
            m = len(p.target)+1
            labels = scorer.labels[i,:m].cpu()
            ix = torch.arange(m)
            comparisons.append(dict(backend=name,pair_id=p.pair_id,direction=p.direction,
                max_probability_difference=float((q[i,:m].exp()-reference[i,:m].exp()).abs().max()),
                sequence_nll_difference=float((q[i,ix,labels]-reference[i,ix,labels]).sum().abs())))
    report = dict(batch_vs_single=results,versus_float64_math=comparisons)
    (HERE/'results/precision_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
