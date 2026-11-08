"""Pass-level statistics (the pass is the independent unit; frames within a pass are correlated).

* ``pass_stats``: exact port of ``scripts/compare_models.pass_stats`` (same RNG draw order, so a
  generator seeded identically gives identical numbers).
* ``paired_contrast``: A - B per frame -> ``pass_stats`` as a dataclass.
* ``holm``: Holm step-down adjusted p-values within a declared family.
* ``mde_per_site``: minimum detectable effect from the pass-level standard error.
* ``loso_aggregate``: per-site results plus a pass-weighted pooled estimate, bootstrapped over
  passes within sites. Each site's values must come from a model that did not train on that site.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["pass_stats", "PassStats", "paired_contrast", "holm", "mde_per_site", "loso_aggregate"]


def pass_stats(diff: npt.NDArray[Any], groups: npt.NDArray[Any], rng: np.random.Generator, n_boot: int = 5000
) -> tuple[float, float, float, float, int]:
    """Mean of per-frame differences, pass-bootstrap 95% CI, pass sign-flip p.

    Returns ``(mean, ci_lo, ci_hi, p, n_passes)``. The mean is ``sum(diff) / n_frames`` (frame
    weighted); the bootstrap resamples whole passes with replacement and recomputes the
    ratio ``sum(pass sums) / sum(pass counts)``; the sign-flip p flips the sign of whole passes
    (exact under H0: the paired difference is symmetric around 0), two-sided, ``>=`` with 1e-12
    slack. Port of v1."""
    passes = np.unique(groups)
    sums = np.array([diff[groups == p].sum() for p in passes])
    counts = np.array([(groups == p).sum() for p in passes])
    obs = sums.sum() / counts.sum()
    idx = rng.integers(0, len(passes), (n_boot, len(passes)))
    boot = sums[idx].sum(1) / np.maximum(counts[idx].sum(1), 1)
    signs = rng.choice([-1.0, 1.0], (n_boot, len(passes)))
    perm = (signs * sums).sum(1) / counts.sum()
    p = (np.abs(perm) >= abs(obs) - 1e-12).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(obs), float(lo), float(hi), float(p), int(len(passes))


@dataclass(frozen=True)
class PassStats:
    mean: float
    ci_lo: float
    ci_hi: float
    p: float
    n_passes: int

    @property
    def excludes_zero(self) -> bool:
        return self.ci_lo > 0 or self.ci_hi < 0


def paired_contrast(a: npt.NDArray[Any], b: npt.NDArray[Any], groups: npt.NDArray[Any],
                    rng: np.random.Generator, n_boot: int = 5000,
                    mask: npt.NDArray[Any] | None = None) -> PassStats:
    """Paired contrast A - B over frames (e.g. dB loss of model A minus baseline B)."""
    a, b, groups = np.asarray(a, float), np.asarray(b, float), np.asarray(groups)
    if not (a.shape == b.shape == groups.shape and a.ndim == 1):
        raise ValueError("a, b, groups must be 1-D and the same length")
    d = a - b
    keep = ~np.isnan(d)
    if mask is not None:
        keep &= np.asarray(mask, bool)
    return PassStats(*pass_stats(d[keep], groups[keep], rng, n_boot))


def holm(pvalues: list[float] | npt.NDArray[Any], alpha: float = 0.05) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Holm-Bonferroni step-down. Returns (adjusted p, reject) in the input order.

    adj_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j)) over the sorted p-values."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj, adj <= alpha


def _pass_se(x: npt.NDArray[Any], groups: npt.NDArray[Any]) -> tuple[float, float, int]:
    """Cluster (ratio-estimator) mean and standard error of a frame-weighted mean over passes."""
    passes = np.unique(groups)
    sums = np.array([x[groups == p].sum() for p in passes])
    counts = np.array([(groups == p).sum() for p in passes], float)
    mean = sums.sum() / counts.sum()
    m = len(passes)
    resid = sums - mean * counts
    se = float(np.sqrt(m / (m - 1) * (resid**2).sum()) / counts.sum()) if m > 1 else float("nan")
    return float(mean), se, m


def mde_per_site(diff: npt.NDArray[Any], groups: npt.NDArray[Any], alpha: float = 0.05,
                 power: float = 0.8) -> dict[str, Any]:
    """Minimum detectable effect of a paired mean difference at this site.

    ``MDE = (z_{1-alpha/2} + z_{power}) * SE`` where SE is the pass-clustered standard error of the
    mean of ``diff`` (`sqrt(m/(m-1) * sum_p (s_p - mean*c_p)^2) / sum c`, s_p the pass sum, c_p the
    pass frame count). Normal approximation; with few passes it is optimistic."""
    nd = NormalDist()
    mean, se, m = _pass_se(np.asarray(diff, float), np.asarray(groups))
    return {"n_passes": m, "mean": mean, "se": se, "mde": (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) * se}


def loso_aggregate(per_site: dict[str, Any], rng: np.random.Generator, n_boot: int = 5000) -> dict[str, Any]:
    """Leave-one-site-out aggregate.

    ``per_site`` maps site -> (values, groups) of frame-level values (a metric, or a paired difference)
    produced by a model that never trained on that site. Returns per-site ``pass_stats`` and a pooled
    estimate ``sum_s m_s * mean_s / sum_s m_s`` (m_s = passes at site s; every pass counts equally,
    each site mean is frame-weighted inside the site). CI: bootstrap passes within each site, recompute
    the pooled estimate; sites are never resampled (they are fixed strata)."""
    sites = list(per_site)
    sums, counts = {}, {}
    for s in sites:
        v, g = np.asarray(per_site[s][0], float), np.asarray(per_site[s][1])
        passes = np.unique(g)
        sums[s] = np.array([v[g == p].sum() for p in passes])
        counts[s] = np.array([(g == p).sum() for p in passes], float)
    m = np.array([len(sums[s]) for s in sites], float)
    weight = m / m.sum()
    site_means = np.array([sums[s].sum() / counts[s].sum() for s in sites])
    pooled = float((weight * site_means).sum())
    boot = np.zeros(n_boot)
    for w, s in zip(weight, sites, strict=True):
        idx = rng.integers(0, len(sums[s]), (n_boot, len(sums[s])))
        boot += w * sums[s][idx].sum(1) / np.maximum(counts[s][idx].sum(1), 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per = {s: pass_stats(np.asarray(per_site[s][0], float), np.asarray(per_site[s][1]), rng, n_boot) for s in sites}
    return {"sites": per, "pooled": pooled, "pooled_ci": (float(lo), float(hi)), "n_passes": int(m.sum())}
