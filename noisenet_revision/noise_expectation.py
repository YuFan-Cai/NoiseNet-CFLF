"""Expected target error for complex Gaussian receiver noise."""
import numpy as np
from scipy.special import i0e, i1e, ive
from scipy.stats import ncx2


def center_error(a, b):
    """Return E[abs(|mu + z|^2 - 1)] for z ~ CN(0, a) and |mu|^2 = b.

    The unit-power case is the center term in Eq. (6). Other values of b
    occur when a Doppler-shifted echo uses the zero-Doppler reference.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.all(a >= 0) and np.all(b >= 0)
    out = np.empty_like(a)

    noiseless = a == 0
    out[noiseless] = abs(b[noiseless] - 1)

    no_signal = (~noiseless) & (b == 0)
    variance = a[no_signal]
    out[no_signal] = 1 - variance + 2 * variance * np.exp(-1 / variance)

    unit = (~noiseless) & (b == 1)
    variance = a[unit]
    out[unit] = (variance + 2) * i0e(2 / variance) + 2 * i1e(2 / variance)

    # For weak targets the CDF form avoids division by sqrt(b).
    weak = (~noiseless) & (b > 0) & (b < 1e-10)
    variance, power = a[weak], b[weak]
    t, nc = 2 / variance, 2 * power / variance
    out[weak] = (
        variance + power - 1 + 2 * ncx2.cdf(t, 2, nc)
        - 2 * variance * ncx2.cdf(t, 4, nc)
        - 2 * power * ncx2.cdf(t, 6, nc)
    )

    general = ~(noiseless | no_signal | unit | weak)
    out[general] = _noncentral_error(a[general], b[general])

    assert np.isfinite(out).all(), "Nonfinite general center expectation"
    assert np.min(out) >= -1e-12, "Negative general center expectation beyond roundoff"
    return np.maximum(out, 0.0)


def _noncentral_error(a, b):
    """Use scaled Bessel functions for positive noise and signal power."""
    root = np.sqrt(b)
    z = 2 * root / a
    factor = np.exp(-(root - 1) ** 2 / a)
    i1 = i1e(z)

    # Use the Bessel recurrence for large arguments.
    i2 = np.empty_like(z)
    small = z <= 50
    i2[small] = ive(2, z[small])
    i2[~small] = i0e(z[~small]) - 2 * i1[~small] / z[~small]

    cdf = ncx2.cdf(2 / a, 2, 2 * b / a)
    return (a + b - 1) * (1 - 2 * cdf) + 2 * (a + b) / root * factor * i1 + 2 * factor * i2
