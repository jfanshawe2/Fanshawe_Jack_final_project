"""Generic Model Predictive Path Integral update (Williams et al., 2017). Knows nothing about drones (SPEC 6.2)."""
import numpy as np


def mppi_update(U, x0, dynamics, cost, noise_sigma, lam, n_samples, rng, terminal=None, u_min=None, u_max=None,
                target_ess=None, include_nominal=False, smooth=0.0):
    """One MPPI iteration: sample, roll out, weight, and move the plan.

    Parameters
    ----------
    U : ndarray (H, m)    current plan.
    x0 : ndarray (n,)     current state.
    dynamics : callable   dynamics(X (K, n), V (K, m)) -> X_next (K, n).
    cost : callable       cost(X (K, n), V (K, m), k) -> (K,), running cost at horizon step k.
    noise_sigma : (m,)    standard deviation of the sampling noise per input.
    lam : float           temperature: small lam means only the best samples count.
    n_samples : int       K, the number of sampled futures.
    rng : numpy Generator
    terminal : callable, optional   terminal(X) -> (K,), added after the last step.
    u_min, u_max : (m,), optional   input limits; samples are clipped before rollout.
    target_ess : float, optional    if given, lam is ignored and the temperature is chosen each update so the effective
        sample size 1 / sum(w^2) is about target_ess (stops the weights collapsing onto one sample as costs grow).
    include_nominal : bool          if True, sample 0 is the current plan itself (zero noise), so an update can never
        be pulled entirely onto noisy samples when the current plan is already the best.
    smooth : float in [0, 1)        low-pass the noise along the horizon (eps_k = smooth*eps_{k-1} + sqrt(1-smooth^2)*n_k),
        giving smooth sampled futures with the same per-step standard deviation.

    Returns
    -------
    U_new : ndarray (H, m), info : dict with "costs" (K,) and "weights" (K,), weights summing to 1.
    """
    U = np.asarray(U, float)
    H, m = U.shape
    eps = rng.standard_normal((n_samples, H, m))
    if smooth > 0:
        for k in range(1, H):
            eps[:, k] = smooth * eps[:, k - 1] + np.sqrt(1 - smooth**2) * eps[:, k]
    eps *= np.asarray(noise_sigma, float)
    if include_nominal:
        eps[0] = 0.0
    V = U[None] + eps
    if u_min is not None or u_max is not None:
        V = np.clip(V, u_min, u_max)
    X = np.repeat(np.asarray(x0, float)[None], n_samples, axis=0)
    S = np.zeros(n_samples)
    for k in range(H):
        S += cost(X, V[:, k], k)
        X = dynamics(X, V[:, k])
    if terminal is not None:
        S += terminal(X)
    # subtracting the minimum leaves the normalised weights unchanged and avoids overflow
    dS = S - S.min()
    if target_ess is not None:
        lam = _temperature_for_ess(dS, target_ess)
    w = np.exp(-dS / lam)
    w /= w.sum()
    U_new = U + np.einsum("k,khm->hm", w, V - U[None])
    return U_new, {"costs": S, "weights": w, "lam": lam}


def _temperature_for_ess(dS, target_ess, iters=40):
    """Bisection in log-space for the temperature whose weights have effective sample size ~ target_ess."""
    if not np.any(dS > 0):
        return 1.0  # all costs equal: every temperature gives uniform weights
    hi = float(dS.max()) * 1e3
    lo = hi * 1e-18  # relative bound, so tiny cost spreads still resolve (stage 2 review N1)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        w = np.exp(-dS / mid)
        ess = w.sum() ** 2 / np.sum(w**2)
        lo, hi = (mid, hi) if ess < target_ess else (lo, mid)
    return np.sqrt(lo * hi)


def shift(U):
    """Receding horizon: drop the step just applied and repeat the last one."""
    return np.concatenate([U[1:], U[-1:]], axis=0)
