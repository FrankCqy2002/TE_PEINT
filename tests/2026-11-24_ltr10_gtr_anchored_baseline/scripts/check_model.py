"""Numerical acceptance checks before fitting; no test-pair predictions."""
from __future__ import annotations
from itertools import product
import math
import time
import numpy as np
from scipy.linalg import expm,expm_frechet
from scipy.stats import binom,nbinom
from common import EXPERIMENT,write_json,inputs,source_hashes
from baseline import GTR,AnchoredTransducer,reference_log_probability


def main():
    start=time.monotonic()
    native=AnchoredTransducer()
    z=np.array([.1,.7,-.3,-.1,.9,.2,-.3,.4])
    gtr=GTR(z)
    distances=np.array([0,1e-10,.01,.5,2.0])
    p,dp=gtr.transitions(distances)
    p_error=max(np.max(np.abs(v-expm(gtr.q*d))) for d,v in zip(distances,p))
    derivative_error=max(np.max(np.abs(dp[i,k]-expm_frechet(gtr.q*d,gtr.dq[k]*d,compute_expm=False)))
                         for i,d in enumerate(distances) for k in range(8))
    assert p_error<1e-12 and derivative_error<1e-11
    assert np.allclose(gtr.pi[:,None]*p,p.transpose(0,2,1)*gtr.pi[None,:])
    assert abs(-gtr.pi@np.diag(gtr.q)-1)<1e-12
    # All-equal exchangeabilities/frequencies must reproduce JC69 exactly.
    jc=GTR(np.zeros(8)).transitions(distances,False)[0]
    jc_error=0.0
    for d,v in zip(distances,jc):
        expected=np.full((4,4),-.25*np.expm1(-4*d/3))
        np.fill_diagonal(expected,.25+.75*np.exp(-4*d/3))
        jc_error=max(jc_error,float(np.max(np.abs(v-expected))))
    assert jc_error<1e-12
    rates=np.array([.15,.2])
    d=.3
    p0,dp0=gtr.transitions([d])
    max_reference_error=0.0
    max_gradient_error=0.0
    for x,y in [('AC','AG'),('AC','ATGC'),('AGC','AC'),('AGTC','ACGC'),('ACGT','AGCTTT')]:
        encode=native.encode
        lp,gradient,_=native.evaluate(encode(x),encode(y),d,p0[0],dp0[0],rates)
        lp_log,gradient_log,_=native.evaluate(encode(x),encode(y),d,p0[0],dp0[0],rates,log_mode=True)
        ref=reference_log_probability(x,y,d,p0[0],rates)
        max_reference_error=max(max_reference_error,abs(lp-ref),abs(lp-lp_log))
        assert np.max(np.abs(gradient-gradient_log))<1e-10
        theta=np.r_[z,np.log(rates)]
        for k in range(10):
            values=[]
            for direction in [-1,1]:
                t=theta.copy(); t[k]+=direction*1e-5
                pt=GTR(t[:8]).transitions([d],False)[0][0]
                values.append(reference_log_probability(x,y,d,pt,np.exp(t[8:])))
            numeric=(values[1]-values[0])/2e-5
            max_gradient_error=max(max_gradient_error,abs(gradient[k]-numeric))
    assert max_reference_error<1e-10 and max_gradient_error<1e-7
    # Enumerate every target up to length five. Its summed DNA probabilities
    # must equal the independent Binomial-survivor + Negative-Binomial-insert
    # length law. The analytic omitted length tail supplies the remaining mass.
    normalization=[]
    for x in ['AC','AGC','ACGT']:
        total=0.0
        for m in range(2,6):
            for letters in product('ACGT',repeat=m):
                y=''.join(letters)
                total+=math.exp(native.evaluate(native.encode(x),native.encode(y),d,p0[0],None,rates,gradients=False)[0])
        n=len(x)-2
        stop=math.exp(-rates[0]*d); survival=math.exp(-rates[1]*d)
        expected=sum(binom.pmf(s,n,survival)*nbinom.cdf(3-s,n+1,stop) for s in range(n+1))
        tail=1-expected
        assert abs(total+tail-1)<1e-11
        normalization.append({'source':x,'enumerated_mass_through_length_5':total,'analytic_omitted_tail':tail})
    settings,data=inputs()
    # Train-only deterministic spread includes short/long/high-distance cases.
    train=data.folds['train'].pairs
    chosen=sorted(set(np.linspace(0,len(train)-1,64,dtype=int).tolist()+[
        max(range(len(train)),key=lambda i:train[i].distance),
        max(range(len(train)),key=lambda i:len(train[i].target))]))
    real_error=0.0; fallback=0
    for i in chosen:
        row=train[i]; pt,dpt=gtr.transitions([row.distance])
        lp,grad,used=native.evaluate(native.encode(row.source),native.encode(row.target),row.distance,pt[0],dpt[0],rates)
        ref=reference_log_probability(row.source,row.target,row.distance,pt[0],rates)
        real_error=max(real_error,abs(lp-ref));fallback+=used
    assert real_error<1e-7
    # Zero distance has exact identity behavior, without an epsilon floor.
    for x,y,expected in [('ACG','ACG',0.0),('ACG','ATG',-math.inf)]:
        assert native.evaluate(native.encode(x),native.encode(y),0,np.eye(4),None,rates,gradients=False)[0]==expected
    result={'status':'passed','gtr_expm_max_error':float(p_error),'frechet_max_error':float(derivative_error),
            'jc69_limit_max_error':jc_error,'tiny_reference_max_error':max_reference_error,
            'analytic_gradient_max_error':max_gradient_error,'normalization':normalization,
            'training_examples_checked':len(chosen),'training_log_reference_max_error':real_error,
            'training_log_fallbacks':fallback,'elapsed_seconds':time.monotonic()-start,
            'source_hashes':source_hashes(),'input_hashes':data.input_hashes}
    write_json(EXPERIMENT/'results/checks.json',result)
    print(result,flush=True)


if __name__=='__main__': main()
