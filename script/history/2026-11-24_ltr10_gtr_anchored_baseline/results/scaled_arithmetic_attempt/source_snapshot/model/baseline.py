"""GTR + geometric indels conditional on two aligned endpoints, not length.

For x of length n >= 2, emit the first anchor via exp(Q*d), generate its
interior from x[1:-1] with n-1 insertion slots, and emit the last anchor.
Every interior alignment is summed. Interior termination is included exactly
once; endpoint survival is imposed, not charged as a probabilistic event.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import math
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

EXPERIMENT = Path(__file__).resolve().parents[1]
EDGES = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]


class GTR:
    """Five log relative exchangeabilities plus three frequency logits.

    GT exchangeability is fixed to one; T frequency logit is fixed to zero.
    Q is normalized so -sum(pi_i * Q_ii) == 1. No fitted distance multiplier
    and no gamma/site-rate mixture is added to the user's requested GTR.
    """

    def __init__(self, parameters):
        z = np.asarray(parameters, dtype=float)
        if z.shape != (8,) or not np.isfinite(z).all():
            raise ValueError("GTR requires eight finite unconstrained parameters")
        self.exchangeabilities = np.exp(np.r_[z[:5], 0.0])
        self.pi = softmax(np.r_[z[5:], 0.0])
        exchange = np.zeros((4,4))
        for rate,(a,b) in zip(self.exchangeabilities, EDGES):
            exchange[a,b] = exchange[b,a] = rate
        raw = exchange*self.pi[None,:]
        np.fill_diagonal(raw, -raw.sum(axis=1))
        normalizer = -self.pi @ np.diag(raw)
        self.q = raw/normalizer
        derivatives = []
        for k in range(8):
            dpi = np.zeros(4)
            de = np.zeros((4,4))
            if k < 5:
                a,b = EDGES[k]
                de[a,b] = de[b,a] = self.exchangeabilities[k]
            else:
                t=k-5
                dpi=-self.pi*self.pi[t]
                dpi[t]+=self.pi[t]
            draw = de*self.pi[None,:] + exchange*dpi[None,:]
            np.fill_diagonal(draw, -draw.sum(axis=1))
            dn = -dpi@np.diag(raw)-self.pi@np.diag(draw)
            derivatives.append(draw/normalizer-raw*dn/normalizer**2)
        self.dq=np.asarray(derivatives)
        root=np.sqrt(self.pi)
        symmetric=root[:,None]*self.q/root[None,:]
        self.values, vectors=eigh(symmetric)
        self.vectors=vectors/root[:,None]
        self.inverse=vectors.T*root[None,:]
        self.rotated_derivatives=self.inverse@self.dq@self.vectors

    def transitions(self, distances, gradients=True):
        """Batched exp(Qd) and Frechet derivatives using the reversible spectrum.

        expm1 avoids subtractive cancellation for very short tree distances.
        The divided difference has its analytic limit at repeated eigenvalues.
        """
        d=np.asarray(distances,dtype=float)
        if d.ndim != 1 or not np.isfinite(d).all() or (d<0).any():
            raise ValueError("Distances must be a nonnegative finite vector")
        e=np.expm1(d[:,None]*self.values)
        p=np.eye(4)[None,:,:]+np.einsum('ia,da,aj->dij',self.vectors,e,self.inverse)
        if (p < -1e-13).any() or not np.allclose(p.sum(axis=2),1,atol=1e-12):
            raise FloatingPointError("Invalid GTR transition probabilities")
        p=np.maximum(p,0.0)
        if not gradients:
            return p,None
        divided=np.empty((len(d),4,4))
        for a in range(4):
            for b in range(4):
                delta=self.values[a]-self.values[b]
                if abs(delta) < 1e-12:
                    divided[:,a,b]=d*np.exp(d*self.values[a])
                else:
                    # Stable and bounded: base the exponential on the larger
                    # eigenvalue and use a nonpositive expm1 argument.
                    hi=max(self.values[a],self.values[b])
                    gap=abs(delta)
                    divided[:,a,b]=np.exp(d*hi)*(-np.expm1(-d*gap))/gap
        dp=np.einsum('ia,kab,dab,bj->dkij', self.vectors,self.rotated_derivatives,divided,self.inverse,optimize=True)
        return p,dp


class AnchoredTransducer:
    """Exact sequence likelihood with fast native forward/backward arithmetic."""

    def __init__(self):
        self.library=ctypes.CDLL(str(EXPERIMENT/'build/forward.so'))
        self.native=self.library.interior_forward
        ints=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
        doubles=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.native.argtypes=[ints,ctypes.c_int,ints,ctypes.c_int,doubles,ctypes.c_double,
                              ctypes.c_double,ctypes.c_int,ctypes.c_int,doubles,ctypes.POINTER(ctypes.c_int)]
        self.native.restype=ctypes.c_double

    @staticmethod
    def encode(sequence):
        if set(sequence)-set('ACGT'):
            raise ValueError("Expected known, ungapped DNA")
        return np.asarray(['ACGT'.index(b) for b in sequence],dtype=np.int32)

    def evaluate(self, source, target, distance, p, dp, rates, *, gradients=True, log_mode=False):
        if len(source)<2 or len(target)<2:
            raise ValueError("Two distinct endpoint positions are required")
        if distance==0:
            return (0.0 if np.array_equal(source,target) else -math.inf), np.zeros(10), False
        if distance<0 or not math.isfinite(distance) or any(r<=0 or not math.isfinite(r) for r in rates):
            raise ValueError("Invalid rates or distance")
        counts=np.zeros(18)
        used_log=ctypes.c_int()
        lp=self.native(source[1:-1],len(source)-2,target[1:-1],len(target)-2,
                       np.ascontiguousarray(p),rates[0]*distance,rates[1]*distance,
                       int(gradients),int(log_mode),counts,ctypes.byref(used_log))
        for i,j in [(source[0],target[0]),(source[-1],target[-1])]:
            lp+=math.log(p[i,j])
            counts[i*4+j]+=1
        gradient=np.zeros(10)
        if gradients:
            matched=counts[:16].sum()-2
            if abs(matched+counts[17]-(len(source)-2))>1e-6 or abs(matched+counts[16]-(len(target)-2))>1e-6:
                raise FloatingPointError("Posterior event counts do not conserve sequence lengths")
            gradient[:8]=np.einsum('ij,kij->k',counts[:16].reshape(4,4),dp/p[None,:,:])
            a,b=np.asarray(rates)*distance
            gradient[8]=counts[16]*a/np.expm1(a)-(len(source)-1)*a
            gradient[9]=counts[17]*b/np.expm1(b)-matched*b
        if not math.isfinite(lp) or lp>1e-8 or not np.isfinite(gradient).all():
            raise FloatingPointError("Invalid sequence likelihood/gradient")
        return lp,gradient,bool(used_log.value)


def reference_log_probability(source, target, distance, p, rates):
    """Independent NumPy log-space sum; no native/scaled arithmetic is reused."""
    if len(source)<2 or len(target)<2:
        return -math.inf
    if distance==0:
        return 0.0 if source==target else -math.inf
    a,b=np.asarray(rates)*distance
    li=math.log(-math.expm1(-a))-math.log(4)
    ld=math.log(-math.expm1(-b))
    x,y=source[1:-1],target[1:-1]
    ids=np.asarray(['ACGT'.index(t) for t in y],dtype=int)
    prefix=np.arange(len(y)+1)*li
    alpha=np.full(len(y)+1,-np.inf)
    alpha[0]=0
    for letter in x:
        beta=prefix+np.logaddexp.accumulate(alpha-prefix)
        nxt=beta-a+ld
        nxt[1:]=np.logaddexp(nxt[1:],beta[:-1]-a-b+np.log(p['ACGT'.index(letter),ids]))
        alpha=nxt
    interior=(prefix+np.logaddexp.accumulate(alpha-prefix))[-1]-a
    return float(interior+np.log(p['ACGT'.index(source[0]),'ACGT'.index(target[0])])
                 +np.log(p['ACGT'.index(source[-1]),'ACGT'.index(target[-1])]))
