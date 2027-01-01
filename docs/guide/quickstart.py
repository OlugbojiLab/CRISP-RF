import numpy as np
from crisprf import fista, forward_radon_freq, kdiag_mask, synth_rf

# Synthetic receiver functions: interfaces at 20 and 70 km
t = np.arange(0.0, 40.0, 0.025)  # time after P, s
p = np.linspace(0.042, 0.080, 60)  # ray parameter, s/km
H, Vp, Vs = [20.0, 50.0, 0.0], [6.3, 8.1, 7.9], [3.6, 4.5, 4.275]
d, _ = synth_rf(H, Vp, Vs, [[0, 0, 0], [-0.05, 0, 0]], p, t, 0.5)

# Sparse Radon model, masking filter, filtered receiver functions
q = np.linspace(-400.0, 400.0, 401)  # curvature, s/(s/km)^2
m = fista(d.T, 0.025, p, q, 0, 10, lam=0.8, maxiter=20, seed=1)
K, _ = kdiag_mask(m.T, t, q, H, Vp, Vs, target=2)
rf = forward_radon_freq((m.T * K).T, 0.025, p, q, flow=0, fhigh=10)

w = (t > 5) & (t < 12)
print(f"Ps trough at {t[w][np.argmin(rf.mean(axis=1)[w])]:.2f} s")
