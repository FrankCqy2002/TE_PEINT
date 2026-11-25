"""Fit ten global parameters on training pairs, freeze, then score fixed test.

Analytic likelihood gradients avoid eleven forward evaluations per optimizer
step. Native CPU code releases the GIL; six threads evaluate independent pairs.
No GPU, alignment band, pair subsampling, or test-dependent model choice is used.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import csv
import json
import math
import multiprocessing
import platform
import sys
import time
import numpy as np
import scipy
from scipy.optimize import minimize
from common import (EXPERIMENT,REPO,TRACKER_PATH,inputs,source_hashes,write_json,
                    sha256,import_file)
from baseline import GTR,AnchoredTransducer,reference_log_probability


def reference_chunk(tasks):
    """Separate processes avoid contention in NumPy's small reference steps."""
    return [reference_log_probability(*task) for task in tasks]


class GTRBenchmark:
    """Jointly fit substitution/indel parameters under the neural target loss."""

    def __init__(self):
        self.settings,self.data=inputs()
        self.hashes=source_hashes()
        self.engine=AnchoredTransducer()
        self.output=EXPERIMENT/'results/fit'
        self.trace=[]
        self.tracker=import_file('gtr_online_tracker',TRACKER_PATH).WandbTracker(
            self.settings['wandb'],EXPERIMENT/'results/tracking')

    def verify(self):
        self.data.verify_unchanged()
        if source_hashes()!=self.hashes:
            raise RuntimeError('Implementation/configuration changed during fit')

    def prepare(self,fold):
        pairs=self.data.folds[fold].pairs
        encoded=[(self.engine.encode(p.source),self.engine.encode(p.target)) for p in pairs]
        distances=np.asarray([p.distance for p in pairs])
        return pairs,encoded,distances

    def evaluate(self,pool,prepared,theta,gradients):
        pairs,encoded,distances=prepared
        gtr=GTR(theta[:8])
        unique,index=np.unique(distances,return_inverse=True)
        p,dp=gtr.transitions(unique,gradients)
        rates=np.exp(theta[8:])
        def one(i):
            x,y=encoded[i]; j=index[i]
            return self.engine.evaluate(x,y,distances[i],p[j],dp[j] if gradients else None,rates,gradients=gradients)
        values=list(pool.map(one,range(len(pairs))))
        likelihoods=np.asarray([v[0] for v in values])
        gradient=np.asarray([v[1] for v in values])
        return likelihoods,gradient,sum(v[2] for v in values)

    def fit(self,pool):
        """This method only constructs a training-fold objective."""
        self.tracker.require_verified()
        prepared=self.prepare('train')
        pairs=prepared[0]
        denom=np.asarray([len(p.target)+1 for p in pairs])
        options=self.settings['optimizer']
        theta=np.r_[np.log(self.settings['initial_exchangeabilities'][:5]),
                    np.log(np.asarray(self.settings['initial_frequencies'][:3])/self.settings['initial_frequencies'][3]),
                    np.log(self.settings['initial_indel_rates'])]
        bounds=[tuple(np.log(options['relative_rate_bounds']))]*5
        bounds+=[tuple(options['frequency_logit_bounds'])]*3
        bounds+=[tuple(np.log(options['indel_rate_bounds']))]*2
        start=time.monotonic()
        cache={}
        def objective(parameters):
            key=tuple(parameters)
            if key in cache: return cache[key]
            now=time.monotonic()
            logp,gradient,fallbacks=self.evaluate(pool,prepared,parameters,True)
            objective_value=-float(np.mean(logp/denom))
            jacobian=-np.mean(gradient/denom[:,None],axis=0)
            if not np.isfinite(objective_value) or not np.isfinite(jacobian).all():
                raise FloatingPointError('Nonfinite fitting objective')
            gtr=GTR(parameters[:8])
            row={'evaluation':len(self.trace)+1,'training_target_ce_nats':objective_value,
                 'training_joint_bpb':float(-logp.sum()/math.log(2)/(denom-1).sum()),
                 'gradient_max':float(np.abs(jacobian).max()),'parameters':parameters.tolist(),
                 'exchangeabilities':gtr.exchangeabilities.tolist(),'frequencies':gtr.pi.tolist(),
                 'indel_rates':np.exp(parameters[8:]).tolist(),'log_fallbacks':fallbacks,
                 'evaluation_seconds':time.monotonic()-now,'elapsed_seconds':time.monotonic()-start}
            self.trace.append(row)
            write_json(self.output/'progress.json',{'status':'fitting','trace':self.trace})
            self.tracker.log({f'baseline_fit/{k}':v for k,v in row.items() if isinstance(v,(float,int))},step=len(self.trace))
            print(json.dumps(row),flush=True)
            cache[key]=(objective_value,jacobian)
            return cache[key]
        result=minimize(objective,theta,jac=True,method=options['method'],bounds=bounds,
                        options={k:options[k] for k in ['maxiter','ftol','gtol']})
        final=objective(result.x)
        self.verify()
        gtr=GTR(result.x[:8])
        fit={'status':'converged' if result.success else 'not_converged',
             'fit_fold':'train','training_rows':len(pairs),'all_training_rows_per_evaluation':True,
             'test_used_for_fitting':False,'validation_used_for_fitting':False,
             'optimizer_success':bool(result.success),'optimizer_message':str(result.message),
             'iterations':int(result.nit),'evaluations':len(self.trace),'objective_nats':final[0],
             'gradient':final[1].tolist(),'theta':result.x.tolist(),
             'exchangeability_order':['AC','AG','AT','CG','CT','GT'],
             'exchangeabilities':gtr.exchangeabilities.tolist(),'stationary_frequencies_ACGT':gtr.pi.tolist(),
             'Q_ACGT':gtr.q.tolist(),'insertion_deletion_rates':np.exp(result.x[8:]).tolist(),
             'insertion_frequencies_ACGT':[.25]*4,'free_parameters':10,
             'boundary_conditioning':'two_aligned_anchors','target_length_conditioning':False,
             'fit_seconds':time.monotonic()-start,'settings':self.settings,
             'source_hashes':self.hashes,'input_hashes':self.data.input_hashes,
             'wandb_run_url':self.tracker.run.url,'trace':self.trace,
             'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__}}
        write_json(self.output/'fit.json',fit)
        if not result.success:
            raise RuntimeError('Optimization did not converge; test scoring was not started')
        # Before accessing the test set, verify final likelihoods on ALL training
        # rows with the independently implemented log-space recurrence.
        self.reference_audit(pool,prepared,result.x,'train')
        return fit

    def reference_audit(self,pool,prepared,theta,fold):
        pairs,_,distances=prepared
        positive=self.evaluate(pool,prepared,theta,False)[0]
        p,_=GTR(theta[:8]).transitions(distances,False)
        rates=np.exp(theta[8:])
        tasks=[(row.source,row.target,row.distance,p[i],rates) for i,row in enumerate(pairs)]
        chunks=[tasks[i:i+32] for i in range(0,len(tasks),32)]
        values=[]
        with ProcessPoolExecutor(self.settings['workers'],mp_context=multiprocessing.get_context('spawn')) as processes:
            for chunk in processes.map(reference_chunk,chunks):
                values.extend(chunk)
                write_json(self.output/'audit_progress.json',{'fold':fold,'completed_rows':len(values),'total_rows':len(pairs)})
        reference=np.asarray(values)
        error=float(np.max(np.abs(positive-reference)))
        result={'status':'passed' if error<1e-7 else 'failed','fold':fold,'rows':len(pairs),
                'maximum_absolute_log_likelihood_error':error,'tolerance':1e-7,
                'implementation':'independent_numpy_log_space_forward_sum'}
        write_json(self.output/f'{fold}_numerical_audit.json',result)
        if error>=1e-7: raise FloatingPointError('Independent log-space likelihood mismatch')
        return positive

    def score(self,pool,fit):
        self.verify()
        if fit['status']!='converged' or fit['fit_fold']!='train':
            raise ValueError('Only a converged training-only fit can score test')
        start=time.monotonic()
        prepared=self.prepare('test')
        logp=self.reference_audit(pool,prepared,np.asarray(fit['theta']),'test')
        pairs=prepared[0]
        rows=[{'row_index':i,'pair_id':p.pair_id,'direction':p.direction,'source_id':p.source_id,
               'target_id':p.target_id,'source_length':len(p.source),'target_length':len(p.target),
               'distance':p.distance,'negative_log_probability':float(-lp),
               'joint_bits':float(-lp/math.log(2))} for i,(p,lp) in enumerate(zip(pairs,logp))]
        with (self.output/'test_scores.tsv').open('x') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]),delimiter='\t')
            writer.writeheader();writer.writerows(rows)
        bases=sum(r['target_length'] for r in rows)
        bits=sum(r['joint_bits'] for r in rows)
        old_path=REPO/'tests/2026-11-19_ltr10_cnn_masked/results/baseline_joint/summary.json'
        cnn_path=REPO/'tests/2026-11-19_ltr10_cnn_pretraining/results/convergence/evolution/test_best.json'
        old=json.loads(old_path.read_text());cnn=json.loads(cnn_path.read_text())
        assert old['input_hashes']==self.data.input_hashes
        assert old['pairs']==cnn['examples']==len(rows) and old['target_DNA_bases']==cnn['bases']==bases
        summary={'status':'complete','model':'GTR_geometric_indels_two_aligned_anchors',
                 'fold':'test','metric':'joint_bpb','joint_bpb':bits/bases,'pairs':len(rows),
                 'target_DNA_bases':bases,'joint_bits':bits,'fit_rows':fit['training_rows'],
                 'free_parameters':10,'mean_substitution_rate':1.0,'distance_rescaled':False,
                 'target_length_conditioning':False,'species_group_weights_used':False,
                 'termination':'implicit_in_interior_transducer_no_extra_END_penalty',
                 'endpoint_conditioning':'first_and_last_source_bases_must_align_to_target_endpoints',
                 'test_used_for_fitting':False,'score_and_independent_audit_seconds':time.monotonic()-start,
                 'previous_JC69_unrestricted_joint_bpb':old['joint_bpb'],'CNN_joint_bpb':cnn['joint_bpb'],
                 'CNN_reduction_relative_to_new_baseline':1-cnn['joint_bpb']/(bits/bases),
                 'fairness_note':'Same pairs, strings, distances and denominator; baseline explicitly conditions on anchor correspondence, which CNN does not enforce.',
                 'input_hashes':self.data.input_hashes,'source_hashes':self.hashes,
                 'fit_sha256':sha256(self.output/'fit.json'),'test_scores_sha256':sha256(self.output/'test_scores.tsv'),
                 'comparison_sha256':{str(p.relative_to(REPO)):sha256(p) for p in [old_path,cnn_path]},
                 'wandb_run_url':self.tracker.run.url}
        self.verify()
        write_json(self.output/'summary.json',summary)
        self.tracker.log({'baseline_test/joint_bpb':summary['joint_bpb'],
                         'baseline_test/pairs':len(rows)},step=len(self.trace)+1)
        print(json.dumps(summary),flush=True)
        return summary

    def run(self):
        checks=json.loads((EXPERIMENT/'results/checks.json').read_text())
        if checks['status']!='passed' or checks['source_hashes']!=self.hashes or checks['input_hashes']!=self.data.input_hashes:
            raise RuntimeError('Run software checks on this exact implementation first')
        self.output.mkdir(exist_ok=False)
        start=time.monotonic()
        try:
            # Reuse only this experiment's verified, matching-endpoint receipt
            # younger than 24 h. This also permits a fresh API read to confirm a
            # delayed server summary after an otherwise successful preflight.
            try:
                self.tracker.require_verified()
            except RuntimeError:
                receipt=self.tracker.preflight()
                if not receipt.get('online_verified'):
                    raise RuntimeError('Online W&B write/read verification failed')
            self.tracker.start('gtr-two-anchor-baseline',{'settings':self.settings,'input_hashes':self.data.input_hashes,
                                                       'source_hashes':self.hashes})
            write_json(self.output/'status.json',{'status':'running','wandb_run_url':self.tracker.run.url})
            with ThreadPoolExecutor(self.settings['workers']) as pool:
                fit=self.fit(pool)
                summary=self.score(pool,fit)
            write_json(self.output/'status.json',{'status':'complete','elapsed_seconds':time.monotonic()-start,
                                                'joint_bpb':summary['joint_bpb']})
        except BaseException as exc:
            write_json(self.output/'status.json',{'status':'failed','error_type':type(exc).__name__,
                                                'elapsed_seconds':time.monotonic()-start})
            raise
        finally:
            self.tracker.finish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorize-fit',action='store_true',required=True)
    parser.parse_args()
    GTRBenchmark().run()
