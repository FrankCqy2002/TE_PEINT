"""Complete audits/scoring from the immutable fit using process-based auditing.

The fitted likelihood/parameters and both scoring implementations are unchanged.
The original runner used Python threads for NumPy's many small operations,
which incurred excessive interpreter contention. Use six independent processes
for the reference only; native forward scoring still uses six threads.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
import multiprocessing
import math
import time
import numpy as np
from common import EXPERIMENT,REPO,write_json,sha256
from baseline import GTR,reference_log_probability
from run import GTRBenchmark


def reference_chunk(tasks):
    """Picklable worker entry; raw sequences remain on this machine."""
    return [reference_log_probability(*task) for task in tasks]


class ProcessAuditBenchmark(GTRBenchmark):
    """Reuse a checked, training-only fit; never invoke optimization."""

    def reference_audit(self,pool,prepared,theta,fold):
        start=time.monotonic()
        pairs,_,distances=prepared
        native=self.evaluate(pool,prepared,theta,False)[0]
        p,_=GTR(theta[:8]).transitions(distances,False)
        rates=np.exp(theta[8:])
        tasks=[(row.source,row.target,row.distance,p[i],rates) for i,row in enumerate(pairs)]
        chunks=[tasks[i:i+32] for i in range(0,len(tasks),32)]
        values=[]
        with ProcessPoolExecutor(self.settings['workers'],mp_context=multiprocessing.get_context('spawn')) as processes:
            for chunk in processes.map(reference_chunk,chunks):
                values.extend(chunk)
                write_json(self.output/'audit_progress.json',{'fold':fold,'completed_rows':len(values),
                    'total_rows':len(pairs),'elapsed_seconds':time.monotonic()-start})
        reference=np.asarray(values)
        error=float(np.max(np.abs(native-reference)))
        receipt={'status':'passed' if error<1e-7 else 'failed','fold':fold,'rows':len(pairs),
                 'maximum_absolute_log_likelihood_error':error,'tolerance':1e-7,
                 'implementation':'independent_numpy_log_space_forward_sum',
                 'parallelism':'six_processes_32_pairs_per_task','elapsed_seconds':time.monotonic()-start}
        write_json(self.output/f'{fold}_numerical_audit.json',receipt)
        print(json.dumps(receipt),flush=True)
        if error>=1e-7: raise FloatingPointError('Independent probability audit failed')
        return native

    def complete(self):
        """Check every original fitted-code/input hash before using saved rates."""
        fit=json.loads((self.output/'fit.json').read_text())
        assert fit['status']=='converged' and fit['fit_fold']=='train' and not fit['test_used_for_fitting']
        assert fit['input_hashes']==self.data.input_hashes
        for path,digest in fit['source_hashes'].items():
            if sha256(REPO/path)!=digest:
                raise RuntimeError(f'Original fitting implementation changed: {path}')
        checks=json.loads((EXPERIMENT/'results/checks.json').read_text())
        assert checks['status']=='passed' and checks['source_hashes']==fit['source_hashes']
        fit_hash=sha256(self.output/'fit.json')
        self.trace=fit['trace']
        self.tracker.require_verified()
        start=time.monotonic()
        try:
            self.tracker.start('gtr-frozen-fit-audit-and-test',{'fit_sha256':fit_hash,
                'fit_wandb_run_url':fit['wandb_run_url'],'settings':self.settings,
                'parameters_refitted':False,'source_hashes':self.hashes})
            write_json(self.output/'status.json',{'status':'auditing_saved_fit','wandb_run_url':self.tracker.run.url})
            with ThreadPoolExecutor(self.settings['workers']) as pool:
                self.reference_audit(pool,self.prepare('train'),np.asarray(fit['theta']),'train')
                summary=self.score(pool,fit)
            assert sha256(self.output/'fit.json')==fit_hash
            write_json(self.output/'status.json',{'status':'complete','joint_bpb':summary['joint_bpb'],
                'completion_seconds':time.monotonic()-start,'fit_seconds':fit['fit_seconds'],
                'fit_unchanged':True,'fit_sha256':fit_hash,'parameters_refitted':False})
        finally:
            self.tracker.finish()


if __name__=='__main__': ProcessAuditBenchmark().complete()
