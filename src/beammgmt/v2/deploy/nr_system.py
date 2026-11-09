"""E9 3GPP system mapping (docs/v2/experiments/E9_system_replay.md): numerology, RS cost, UCI bits, latency, spectral
efficiency, and the GPS degradation applied to a drive before replay.

Standards basis and the stated assumptions are listed in section 3 of the pre-registration. Everything here is a
deterministic function of a replay; the loss itself is never recomputed (it always comes from ``replay_drive``).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import replace

import numpy as np

from beammgmt.v2.pipeline._compat import Arr

from .replay import NUM_BEAMS, Drive

__all__ = [
    "SYMBOLS_PER_MS", "SLOT_MS", "RS_SYMBOLS_PER_SLOT", "SE_MAX", "SHANNON_ALPHA", "SNR_MIN_DB", "INFER_P95_MS",
    "FULL_REPORT_BITS", "SEED_GPS", "airtime", "shared_symbols", "specific_symbols", "crossover_dl", "crossover_ul",
    "cri_bits", "uci_bits", "latency_ms", "spectral_efficiency", "snr_lin", "degrade_gps",
]

SYMBOLS_PER_MS = 112  # FR2, mu = 3 (120 kHz): 8 slots/ms x 14 symbols
SLOT_MS = 0.125
RS_SYMBOLS_PER_SLOT = 12  # assumption: 2 symbols per slot reserved for control
SE_MAX = 7.4063  # TS 38.214 Table 5.1.3.1-2, MCS 27 (256QAM)
SHANNON_ALPHA = 0.6  # TR 36.942 A.2 attenuated Shannon
SNR_MIN_DB = -10.0
INFER_P95_MS = 0.61  # measured, INT8 batch 1 one thread (outputs/v2/deploy/export_report.json)
RSRP_BITS, DIFF_RSRP_BITS, MAX_REPORTED = 7, 4, 4  # TS 38.212 Table 6.3.1.1.2-6; TS 38.214 5.2.1.4.3
SEED_GPS = 20261119


def cri_bits(k: int) -> int:
    """CRI width for a resource set of k resources: ceil(log2 k)."""
    return int(math.ceil(math.log2(k))) if k > 1 else 0


FULL_REPORT_BITS = MAX_REPORTED * cri_bits(NUM_BEAMS) + RSRP_BITS + (MAX_REPORTED - 1) * DIFF_RSRP_BITS  # 43


def airtime(symbols_per_period: float, period_ms: float) -> float:
    """Fraction of the OFDM symbols of one period spent on beam-management RS."""
    return float(symbols_per_period) / (period_ms * SYMBOLS_PER_MS)


def shared_symbols(link: str, n_ue: int, s: int = 1, mux: int = 1) -> float:
    """One full sweep per period: DL broadcast (independent of N) or UL SRS with ``mux`` UEs per symbol."""
    if link == "DL":
        return float(NUM_BEAMS * s)
    if link == "UL":
        return float(NUM_BEAMS * s * math.ceil(n_ue / mux))
    raise ValueError(link)


def specific_symbols(n_ue: int, kbar: float, s: int = 1) -> float:
    """UE-specific predicted sets, not multiplexed across UEs."""
    return float(n_ue * kbar * s)


def crossover_dl(kbar: float, s_shared: int, s: int = 1) -> int:
    """Largest N at which N UE-specific sets cost at most one shared DL sweep."""
    return int(math.floor(NUM_BEAMS * s_shared / (kbar * s))) if kbar > 0 else 10**9


def crossover_ul(kbar: float, mux: int, n_max: int = 4096) -> int | None:
    """Largest N <= n_max at which UE-specific sets cost at most a shared UL sweep; None if cheaper at every N."""
    last = 0
    for n in range(1, n_max + 1):
        if specific_symbols(n, kbar) <= shared_symbols("UL", n, mux=mux):
            last = n
    return None if last == n_max else last


def uci_bits(k: int, full_frac: float, ue_side: bool) -> tuple[float, float]:
    """(mean beam UCI bits per occasion, mean report instances per occasion) in the UE-DL mapping.

    Full sweep: one report of 4 CRI + 7-bit RSRP + 3 differential. K-set: CRI over K + 7 bits; a UE-side model also
    sends its predicted set (6 bits per beam, at most 4 beams per report)."""
    kset_bits = float(cri_bits(k) + RSRP_BITS)
    kset_reports = 1.0
    if ue_side:
        kset_bits += cri_bits(NUM_BEAMS) * k
        kset_reports += math.ceil(k / MAX_REPORTED)
    return (full_frac * FULL_REPORT_BITS + (1 - full_frac) * kset_bits,
            full_frac * 1.0 + (1 - full_frac) * kset_reports)


def latency_ms(kbar: float, learned: bool) -> float:
    """Inference plus sweep duration of one occasion (procedural constants common to all strategies omitted)."""
    return (INFER_P95_MS if learned else 0.0) + math.ceil(kbar / RS_SYMBOLS_PER_SLOT) * SLOT_MS


def snr_lin(p_lin: Arr, noise_floor: float | Arr, offset_db: float) -> Arr:
    """Noise-subtracted SNR of a received power plus a link-budget offset."""
    p = np.asarray(p_lin, np.float64)
    return np.asarray(np.maximum(p - noise_floor, 0.01 * noise_floor) / noise_floor * 10.0 ** (offset_db / 10.0))


def spectral_efficiency(snr: Arr) -> Arr:
    """Attenuated Shannon, 0 below -10 dB, capped at the 256QAM maximum."""
    s = np.asarray(snr, np.float64)
    se = np.minimum(SHANNON_ALPHA * np.log2(1.0 + s), SE_MAX)
    return np.asarray(np.where(10.0 * np.log10(np.maximum(s, 1e-30)) < SNR_MIN_DB, 0.0, se))


def degrade_gps(drive: Drive, delay: int, sigma_m: float, mode: str = "white", seed: int = SEED_GPS) -> Drive:
    """The drive as a system with delayed, noisy positions sees it (E9 section 5).

    ``white``: independent N(0, sigma^2) per axis per fix; ``bias``: one constant per-axis offset per drive. The
    standard-normal draw depends only on the drive and the mode, so cells with different sigma share it. At frame t
    the system sees the fix of frame t - delay with its validity (arrival-time stamped: the age is not known); frames
    before ``delay`` have no fix. With delay 0 and sigma 0 the drive is returned unchanged."""
    if mode not in ("white", "bias"):
        raise ValueError(mode)
    if delay < 0 or sigma_m < 0:
        raise ValueError("delay and sigma must be >= 0")
    if delay == 0 and sigma_m == 0:
        return drive
    pos, valid = drive.pos.copy(), drive.gps_valid.copy()
    if sigma_m > 0:
        rng = np.random.default_rng([seed, zlib.crc32(drive.name.encode()), 0 if mode == "white" else 1])
        z = rng.standard_normal((len(drive), 2)) if mode == "white" else np.broadcast_to(rng.standard_normal(2),
                                                                                       (len(drive), 2))
        pos = np.where(valid[:, None], pos + sigma_m * z, pos)
    if delay > 0:
        p2, v2 = np.zeros_like(pos), np.zeros_like(valid)
        if delay < len(drive):
            p2[delay:], v2[delay:] = pos[:-delay], valid[:-delay]
        pos, valid = p2, v2
    return replace(drive, pos=pos, gps_valid=valid)
