"""Gaussian MEM, equal inclusion odds, Kaizer et al. doi:10.1093/biostatistics/kxx031.

Independent implementation of equations (3.1)-(3.3). The flat reference
measure follows the published convention in the given measurement units.
Report protocol equal-tail intervals, rather than the article's HPD intervals.
"""
import numpy as np
from scipy.special import logsumexp, ndtr

def evaluate(h,info,units,y,J,Jplan,method):
    k=h.shape[1]
    mask=(np.arange(2**k)[:,None] >> np.arange(k)) & 1
    inc=mask*info
    prec=J+inc.sum(axis=1)
    offset=h-y[:,None]
    m=offset @ inc.T / prec
    # Integrated Gaussian likelihood ratio relative to the all-excluded model.
    rss=offset**2 @ inc.T - prec*m**2
    logits=.5*(mask @ np.log(info/(2*np.pi)) + np.log(J/prec)-rss)
    w=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    sd=1/np.sqrt(prec)
    loc=(w*m).sum(axis=1)
    var=(w*(sd**2+(m-loc[:,None])**2)).sum(axis=1)
    def quant(p):
        lo=(m-10*sd).min(axis=1); hi=(m+10*sd).max(axis=1)
        for _ in range(40):
            x=(lo+hi)/2
            less=(w*ndtr((x[:,None]-m)/sd)).sum(axis=1)<p
            lo=np.where(less,x,lo);hi=np.where(less,hi,x)
        return y+(lo+hi)/2
    return dict(mean=y+loc,sd=np.sqrt(var),lo=quant(.025),hi=quant(.975))
