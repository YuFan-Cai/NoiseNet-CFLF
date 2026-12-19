"""Exact noncentral complex-Gaussian target error used in refined evaluation."""
import numpy as np
from scipy.special import i0e, i1e, ive
from scipy.stats import ncx2


def center_error(a,b):
    """E| |mu+z|^2 - 1 |, |mu|^2=b and z~CN(0,a).

    Noncentral-chi-square truncated first moment plus CDF recurrence, using
    scaled Bessel functions. b=1 reduces to the existing zero-Doppler formula.
    The evaluated physical a/b range and finite/nonnegative results are audited.
    """
    a,b=np.broadcast_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float))
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.all(a>=0) and np.all(b>=0)
    out=np.empty_like(a);zero_a=a==0;out[zero_a]=abs(b[zero_a]-1)
    zero_b=(~zero_a)&(b==0);aa=a[zero_b]
    out[zero_b]=1-aa+2*aa*np.exp(-1/aa)
    unit=(~zero_a)&(b==1);aa=a[unit]
    out[unit]=(aa+2)*i0e(2/aa)+2*i1e(2/aa)
    tiny=(~zero_a)&(b>0)&(b<1e-10);aa,bb=a[tiny],b[tiny]
    t,nc=2/aa,2*bb/aa
    out[tiny]=aa+bb-1+2*ncx2.cdf(t,2,nc)-2*aa*ncx2.cdf(t,4,nc)-2*bb*ncx2.cdf(t,6,nc)
    other=~(zero_a|zero_b|unit|tiny);aa,bb=a[other],b[other]
    root=np.sqrt(bb);z=2*root/aa;factor=np.exp(-(root-1)**2/aa)
    i1=i1e(z);i2=np.empty_like(z);small=z<=50
    i2[small]=ive(2,z[small]);i2[~small]=i0e(z[~small])-2*i1[~small]/z[~small]
    cdf=ncx2.cdf(2/aa,2,2*bb/aa)
    out[other]=(aa+bb-1)*(1-2*cdf)+2*(aa+bb)/root*factor*i1+2*factor*i2
    assert np.isfinite(out).all(), 'Nonfinite general center expectation'
    assert np.min(out)>=-1e-12, 'Negative general center expectation beyond roundoff'
    return np.maximum(out,0.)
