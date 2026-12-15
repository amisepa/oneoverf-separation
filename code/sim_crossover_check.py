"""Does the crossover check give the right answer when the truth is known?

The check estimates the crossover lambda* = s_a / s_b (s_a, s_b: the effect on
ln a and on ln b) and places it from the 90% t intervals of the effect at
lambda = 0 and at lambda = 1: "inside" if both exclude 0 with opposite signs,
"outside" if both exclude 0 with the same sign, "undetermined" otherwise
(lambda_curve.placement). Here data are simulated with a known lambda*, and the
same rule is applied. Two parts:

inference   ln a and ln b per participant are drawn directly, with the effect
            on ln b, the residual spread and the sample size of each of the 13
            re-tested claims (DESIGNS), and over a generic grid of sample and
            effect sizes. Tests the bootstrap and the rule, not the spectra.
            Residuals are Gaussian, or skewed like the real ln a (skew -0.9).
            The generic grid includes no effect at all (s_a = s_b = 0), where
            lambda* does not exist.
pipeline    signals are synthesised in the time domain, and the background fit
            (power law, Whittle deviance), the individual
            alpha frequency and a = total - b are computed as for the real
            data; participants with a <= 0 are dropped. Power in the rhythm is
            a = c b^lambda with c independent of b given the predictor, for
            lambda = 0, 0.5 and 1, and the effect on ln c is set so that
            lambda* takes the wanted value: the check should find lambda*
            whatever the coupling. "clean" spectra match the fitted model;
            "harmonic" spectra also have a peak at 2 x the alpha frequency (0.35 of
            the fundamental's relative height), and "harmonic + plateau" spectra a
            flat floor too (0.25 of the background at 40 Hz); the fit ignores both.
            "HBN-like harmonic" (0.15) has the excess of the median eyes-closed HBN
            spectrum near 20 Hz: 0.35 / 0.51 / 0.24 of the fitted background at 17.5 /
            19.5 / 21.5 Hz, against 0.45 / 0.50 / 0.24 in hbn_lambda_spectrum.csv. It is
            an upper bound: the real spectra also lie about 0.3 above the fit at
            12-16 Hz, so only part of that excess is a harmonic. 0.35 is a stress test.
            Each data set is analysed with 6-16 Hz censored (primary) and with
            6-25 Hz censored, which leaves the harmonic out.

Per cell: share of data sets placed inside / outside / undetermined, the same
for the rule used before (_share: Bayesian-bootstrap share of crossovers in
[0, 1] at least 0.95 or at most 0.05) and for that share under a bivariate t
distribution of the two effects (_t, as breadth_summary.paired_checks), the coverage of the 95%
highest-density interval of lambda*, over all data sets and over those where
the paper reports one (interval of s_b excludes 0), and the median estimate.
For the pipeline also lam_star_pooled = mean s_a / mean s_b over repetitions
(estimation bias without the noise of a ratio) and the same for the noise-free
a and b of the same participants (lam_star_oracle).

Usage: python sim_crossover_check.py --check
       python sim_crossover_check.py inference [--reps 4000] [--workers 8]
       python sim_crossover_check.py pipeline [--scale 1] [--workers 8]
Writes results/sim_crossover_inference.csv and results/sim_crossover_pipeline.csv
after every block of cells; a run that was stopped continues where it ended.
"""
import argparse
import os
import sys
import time
import zlib

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed, parallel_config

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)

NBOOT = 2000
SEED = 20261211

# The 13 claims: n, design, effect on ln a and on ln b (per s.d. of the predictor
# for regressions, mean change for paired designs), residual s.d. of ln a and ln b
# and their correlation. Group-level numbers from the per-participant files.
DESIGNS = {
    "HBN age, eyes closed": (2350, "between", -0.175, -0.337, 1.416, 0.886, 0.64),
    "HBN age, eyes open": (2110, "between", -0.361, -0.355, 1.454, 0.772, 0.49),
    "Dortmund age, eyes closed": (573, "between", -0.407, -0.127, 1.588, 0.672, 0.62),
    "Dortmund age, eyes open": (454, "between", -0.495, -0.041, 1.550, 0.571, 0.42),
    "LEMON age group": (209, "between", -0.441, -0.137, 1.506, 0.755, 0.73),
    "VitalDB age, propofol": (2945, "between", -0.358, -0.059, 0.852, 0.529, 0.65),
    "VitalDB age, sevoflurane": (1331, "between", -0.250, 0.035, 0.910, 0.597, 0.42),
    "Sedation, anteriorization": (7, "paired", 1.205, 0.477, 0.498, 0.301, 0.76),
    "Sedation, frontal alpha": (19, "paired", 0.372, 0.798, 1.239, 0.439, -0.06),
    "Sedation, posterior alpha": (20, "paired", -0.314, 0.369, 0.858, 0.377, 0.45),
    "Induction, delta": (14, "paired", 1.252, 0.767, 1.313, 0.953, 0.83),
    "Induction, alpha": (14, "paired", 1.409, 0.684, 1.423, 0.387, -0.02),
    "Induction, beta": (14, "paired", 1.738, 0.425, 0.776, 0.506, 0.33),
}
LAM_STARS = (-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


# ---------------------------------------------------------------- inference
def hdi_rows(x, mass=0.95):
    """Shortest interval holding `mass` of each row of x (as lambda_curve.hdi)."""
    x = np.sort(x, axis=1)
    n = int(np.floor(mass * x.shape[1]))
    w = x[:, n:] - x[:, :x.shape[1] - n]
    i = np.argmin(w, axis=1)
    r = np.arange(x.shape[0])
    return x[r, i], x[r, i + n]


def moments(Y, x):
    """Columns whose weighted means give the effects. Y: (D, n, 2), x: (D, n) or None."""
    if x is None:
        return Y
    x = x[..., None]
    return np.concatenate([x, x * x, Y, x * Y], axis=2)        # (D, n, 6)


def effects(M, paired):
    """(s_a, s_b) from weighted means M (..., 2 or 6)."""
    if paired:
        return M
    var = M[..., 1] - M[..., 0] ** 2
    return (M[..., 4:6] - M[..., :1] * M[..., 2:4]) / var[..., None]


def place(Y, x, rng, nboot=NBOOT):
    """The check on D data sets of n participants each.

    Y: (D, n, 2) with ln a and ln b (or their paired changes); x: (D, n) or
    None. The data sets of one call share the bootstrap weights, which leaves
    each result what effect_curve would give up to Monte Carlo error."""
    D, n, _ = Y.shape
    paired = x is None
    if not paired:
        x = x - x.mean(1, keepdims=True)
    F = moments(Y, x)
    s = effects(F.mean(1), paired)                              # (D, 2)
    G = F.transpose(1, 0, 2).reshape(n, -1)                     # one product for all data sets
    wmean = lambda W: (W @ G).reshape(nboot, D, -1).transpose(1, 0, 2)
    W = rng.standard_exponential((nboot, n))
    W /= W.sum(1, keepdims=True)                                # Dirichlet(1, ..., 1)
    bayes = effects(wmean(W), paired)                            # (D, nboot, 2)
    C = rng.multinomial(n, np.full(n, 1 / n), nboot) / n
    sb_boot = effects(wmean(C), paired)[..., 1]
    lo, hi = np.nanpercentile(sb_boot, [2.5, 97.5], axis=1)
    ls = bayes[..., 0] / bayes[..., 1]
    h_lo, h_hi = hdi_rows(ls)
    # bivariate t: effect + (residual covariance x leverage)^(1/2) z / sqrt(chi2 / df)
    if paired:
        R, df, lev = Y - s[:, None], n - 1, 1 / n
    else:
        R = Y - Y.mean(1, keepdims=True) - x[..., None] * s[:, None]
        df, lev = n - 2, 1 / (x ** 2).sum(1)[:, None, None]
    # t statistics of the effect at lambda = 0 and 1 (HC3 for regressions), as end_intervals
    E = np.stack([R[..., 0], R[..., 0] - R[..., 1]], 2)                         # residuals
    if paired:
        se = np.sqrt((E ** 2).sum(1) / df / n)
    else:
        E = E / (1 - 1 / n - x ** 2 * lev[:, 0])[..., None]
        se = np.sqrt(((x[..., None] * E) ** 2).sum(1)) * lev[:, 0]
    c90 = stats.t.ppf(0.95, df)
    end = np.stack([s[:, 0], s[:, 0] - s[:, 1]], 1) / se
    sure = (np.abs(end) > c90).all(1)
    same = end[:, 0] * end[:, 1] > 0
    L = np.linalg.cholesky(R.transpose(0, 2, 1) @ R / df * lev)
    z = rng.standard_normal((nboot, 2)) / np.sqrt(rng.chisquare(df, nboot) / df)[:, None]
    t = s[:, None] + z @ L.transpose(0, 2, 1)
    lt = t[..., 0] / t[..., 1]
    return dict(s_a=s[:, 0], s_b=s[:, 1], lam=s[:, 0] / s[:, 1], hdi_lo=h_lo, hdi_hi=h_hi,
                bounded=np.sign(lo) == np.sign(hi), inside=sure & ~same, outside=sure & same,
                p=np.mean((ls >= 0) & (ls <= 1), axis=1),
                p_t=np.mean((lt >= 0) & (lt <= 1), axis=1))


def summarise(r, lam_star):
    """Rates over data sets. lam_star None: no effect, so no true crossover."""
    out = {}
    for k, i, o in (("", r["inside"], r["outside"]),
                    ("_share", r["p"] >= 0.95, r["p"] <= 0.05),
                    ("_t", r["p_t"] >= 0.95, r["p_t"] <= 0.05)):
        out["inside" + k], out["outside" + k] = np.mean(i), np.mean(o)
        out["undetermined" + k] = 1 - out["inside" + k] - out["outside" + k]
    b = r["bounded"]
    out.update(bounded=b.mean(), lam_median=np.median(r["lam"]))
    if lam_star is not None:
        cov = (r["hdi_lo"] <= lam_star) & (lam_star <= r["hdi_hi"])
        out.update(hdi_cover=cov.mean(), hdi_cover_bounded=cov[b].mean() if b.any() else np.nan)
        truth = ("edge" if lam_star in (0.0, 1.0) else
                 "inside" if 0 < lam_star < 1 else "outside")
        out["truth"] = truth
        if truth != "edge":
            other = "outside" if truth == "inside" else "inside"
            for k in ("", "_share", "_t"):
                out["correct" + k], out["wrong" + k] = out[truth + k], out[other + k]
    else:
        out["truth"] = "no effect"
    return out


def draw_inference(D, n, paired, s_a, s_b, sd_a, sd_b, r, resid, rng):
    """ln a and ln b (or their changes) with known effects. Returns Y (D, n, 2), x."""
    zb = rng.standard_normal((D, n))
    if resid == "gaussian":
        za = rng.standard_normal((D, n))
    else:                                   # gamma noise; skew of e_a about -0.9 at r = 0.5
        k = 4.0 * (1 - r ** 2) ** 3 / 0.9 ** 2
        za = -(rng.standard_gamma(k, (D, n)) - k) / np.sqrt(k)
    e_a = sd_a * (r * zb + np.sqrt(1 - r ** 2) * za)
    Y = np.stack([e_a, sd_b * zb], axis=2)
    if paired:
        return Y + np.array([s_a, s_b]), None
    x = rng.uniform(-np.sqrt(3), np.sqrt(3), (D, n))            # s.d. 1
    return Y + x[..., None] * np.array([s_a, s_b]), x


def inference_cells():
    cells = []
    for name, (n, design, sa, sb, sda, sdb, r) in DESIGNS.items():
        for resid in ("gaussian", "skewed"):
            base = dict(block="claims", name=name, n=n, design=design, resid=resid,
                        s_b=sb, sd_a=sda, sd_b=sdb, r=r)
            cells += [dict(base, kind="grid", lam_star=ls, s_a=ls * sb) for ls in LAM_STARS]
            cells.append(dict(base, kind="as observed", lam_star=sa / sb, s_a=sa))
    for n in (7, 10, 14, 20, 40, 80, 200, 600, 2000):
        base = dict(block="generic", name="paired", n=n, design="paired", resid="gaussian",
                    sd_a=2.0, sd_b=1.0, r=0.5)
        for d in (0.25, 0.5, 1.0, 2.0):     # effect on ln b, in its own s.d.
            cells += [dict(base, kind="grid", lam_star=ls, s_a=ls * d, s_b=d)
                      for ls in LAM_STARS]
        cells.append(dict(base, kind="no effect", lam_star=None, s_a=0.0, s_b=0.0))
    return cells


def cell_key(c):
    return "|".join(f"{k}={c[k]}" for k in sorted(c))


def rng_for(*parts):
    return np.random.default_rng([SEED, *(zlib.crc32(str(p).encode()) for p in parts)])


def run_inference(c, reps):
    n, paired = c["n"], c["design"] == "paired"
    reps = reps if n < 1000 else reps // 2
    chunk = 100
    got = []
    for j in range(0, reps, chunk):
        rng = rng_for("inference", cell_key(c), j)
        Y, x = draw_inference(min(chunk, reps - j), n, paired, c["s_a"], c["s_b"], c["sd_a"],
                              c["sd_b"], c["r"], c["resid"], rng)
        got.append(place(Y, x, rng))
    r = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    return dict(c, key=cell_key(c), reps=reps, **summarise(r, c["lam_star"]))


# ----------------------------------------------------------------- pipeline
SRATE, WIN = 128.0, 4.0        # nothing above 55 Hz is analysed
CENSORS = {"6-16": (6.0, 16.0), "6-25": (6.0, 25.0)}
SPECTRA = {"clean": (0.0, 0.0), "HBN-like harmonic": (0.15, 0.0), "harmonic": (0.35, 0.0),
           "harmonic + plateau": (0.35, 0.25)}
# n, design, s_b, residual s.d. of ln a and ln b, seconds of EEG, fit range, data sets
PIPE = {
    "paired, n = 20": dict(n=20, design="paired", s_b=0.5, sd_a=0.86, sd_b=0.38, dur=120.0,
                           fit=(2.0, 45.0), reps=500),
    "between, n = 209": dict(n=209, design="between", s_b=-0.30, sd_a=1.45, sd_b=0.75, dur=60.0,
                             fit=(2.0, 45.0), reps=200),
    "between, n = 2350": dict(n=2350, design="between", s_b=-0.337, sd_a=1.416, sd_b=0.886,
                              dur=60.0, fit=(2.0, 55.0), reps=30),
}
PIPE_LAM_STARS = (-0.5, 0.25, 0.5, 0.75, 1.5, 3.0)
LN_REL = np.log(4.66)          # median a / b, HBN eyes closed
LN_B0 = np.log(1.53)           # median b, HBN eyes closed


def welch_batch(S_of, m, dur, rng):
    """Welch spectra (4-s Hann, 50% overlap) of m Gaussian processes whose one-sided
    PSDs are S_of(f), shape (m, n_f). Returns f, P (m, n_f), without f = 0."""
    n = int(SRATE * dur)
    fg = np.fft.rfftfreq(n, 1 / SRATE)
    S = np.zeros((m, fg.size))
    S[:, 1:] = S_of(fg[1:])
    amp = np.sqrt(S * SRATE * n / 4.0)                  # per real and imaginary part
    X = amp * (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape))
    X[:, -1] = np.sqrt(2.0) * amp[:, -1] * rng.standard_normal(m)
    x = np.fft.irfft(X, n=n, axis=1)
    nper = int(WIN * SRATE)
    win = np.hanning(nper + 1)[:nper]
    seg = np.lib.stride_tricks.sliding_window_view(x, nper, axis=1)[:, ::nper // 2]
    seg = (seg - seg.mean(2, keepdims=True)) * win
    P = np.mean(np.abs(np.fft.rfft(seg, axis=2)) ** 2, axis=1) * 2.0 / (SRATE * np.sum(win ** 2))
    return np.fft.rfftfreq(nper, 1 / SRATE)[1:], P[:, 1:]


def fit_power_law(P, f, n_iter=40):
    """Whittle-deviance fit of 10^b / f^chi to each row of P (m, n_f).

    For a given chi the best level is mean(P f^chi), so the deviance reduces to
    n ln mean(P f^chi) - chi sum(ln f), convex in chi: Newton steps on all rows
    at once. Same optimum as ap_models.fit_aperiodic(model="fixed") (--check)."""
    lf = np.log(f)
    lP, c = np.log(P), lf.mean()
    chi = np.clip(-((lP - lP.mean(1, keepdims=True)) @ (lf - c)) / np.sum((lf - c) ** 2), 0.05, 6)
    for _ in range(n_iter):
        e = lP + chi[:, None] * lf
        w = np.exp(e - e.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        m1 = w @ lf
        step = (m1 - c) / (w @ lf ** 2 - m1 ** 2)
        new = np.clip(chi - np.clip(step, -1, 1), 0.05, 6.0)
        done = np.max(np.abs(new - chi)) < 1e-10
        chi = new
        if done:
            break
    return np.log(np.mean(np.exp(lP + chi[:, None] * lf), axis=1)), chi   # ln level, exponent


def analyse(P, f, fit, censor=(6.0, 16.0)):
    """ln a (nan when a <= 0) and ln b in the individual alpha band, per row of P."""
    sel = (f >= fit[0]) & (f <= fit[1])
    f, P = f[sel], P[:, sel]
    keep = (f < censor[0]) | (f > censor[1])
    # individual alpha frequency: largest residual above a censored log-log line
    X = np.column_stack([np.ones(keep.sum()), np.log(f[keep])])
    beta = np.linalg.lstsq(X, np.log(P[:, keep]).T, rcond=None)[0]
    s = (f >= 6) & (f <= 14)
    resid = P[:, s] - np.exp(beta[0][:, None] + beta[1][:, None] * np.log(f[s]))
    iaf = f[s][np.argmax(resid, axis=1)]
    band = np.abs(f - iaf[:, None]) <= 2.0
    lev, chi = fit_power_law(P[:, keep], f[keep])
    L = np.exp(lev[:, None] - chi[:, None] * np.log(f))
    nb = band.sum(1)
    b = (L * band).sum(1) / nb
    a = (P * band).sum(1) / nb - b
    ok = (a > 0) & (resid.max(1) > 0)
    return np.where(ok, np.log(np.where(ok, a, 1.0)), np.nan), np.log(b)


def spectra(lna, lnb, chi, cf, extra, dur, rng, block=64):
    """Signals with band power a and b around cf (each a mean over cf +/- 2 Hz).
    extra: relative height of the harmonic, floor relative to the background at 40 Hz."""
    harmonic, plateau = extra
    out, off = [], np.linspace(-2, 2, 17)
    for i in range(0, lna.size, block):
        s = slice(i, i + block)
        c, x, A, B = (v[s][:, None] for v in (cf, chi, np.exp(lna), np.exp(lnb)))
        bw = 1.2
        floor = plateau * 40.0 ** -x
        K = B / np.mean((c + off) ** -x, axis=1, keepdims=True)
        H = A / np.mean(np.exp(-0.5 * (off / bw) ** 2))

        def S_of(f):
            L = K * np.exp(-x * np.log(f))
            S = L + K * floor
            p = f < 45                                  # both peaks are nil above
            S[:, p] += H * np.exp(-0.5 * ((f[p] - c) / bw) ** 2)
            if harmonic:
                Lcf = K * c ** -x
                S[:, p] += harmonic * H / Lcf * np.exp(-0.5 * ((f[p] - 2 * c) / (1.6 * bw)) ** 2) * L[:, p]
            return S
        f, P = welch_batch(S_of, c.size, dur, rng)
        out.append(P)
    return f, np.vstack(out)


def one_dataset(d, lam, lam_star, extra, rng):
    """Simulate one data set with coupling lam and crossover lam_star, and place it
    with each censor window. Returns {window: result}."""
    n, s_b = d["n"], d["s_b"]
    gamma = (lam_star - lam) * s_b                      # effect on ln c
    sd_c = np.sqrt(d["sd_a"] ** 2 - (lam * d["sd_b"]) ** 2)
    e_b, e_c = d["sd_b"] * rng.standard_normal(n), sd_c * rng.standard_normal(n)
    cf = np.clip(9.5 + rng.standard_normal(n), 8.0, 12.0)
    chi = np.clip(2.0 + 0.4 * rng.standard_normal(n), 0.9, 3.2)
    lnc0 = LN_REL + (1 - lam) * LN_B0
    if d["design"] == "paired":
        b0 = LN_B0 + 0.6 * rng.standard_normal(n)
        c0 = lnc0 + 0.8 * rng.standard_normal(n)
        b1, c1 = b0 + s_b + e_b, c0 + gamma + e_c
        chi1 = np.clip(chi + 0.15 + 0.15 * rng.standard_normal(n), 0.9, 3.4)
        a0, a1 = c0 + lam * b0, c1 + lam * b1
        (f, P0), (_, P1) = (spectra(a, b, x, cf, extra, d["dur"], rng)
                            for a, b, x in ((a0, b0, chi), (a1, b1, chi1)))
        T, x = np.column_stack([a1 - a0, b1 - b0]), None
    else:
        x = rng.uniform(-np.sqrt(3), np.sqrt(3), n)
        b, c = LN_B0 + s_b * x + e_b, lnc0 + gamma * x + e_c
        a = c + lam * b
        f, P1 = spectra(a, b, chi, cf, extra, d["dur"], rng)
        T = np.column_stack([a, b])
    full = None if x is None else (x - x.mean())[None]
    o = effects(moments(T[None], full).mean(1), x is None)[0]
    out = {}
    for name, censor in CENSORS.items():
        Y = np.column_stack(analyse(P1, f, d["fit"], censor))
        if x is None:
            Y = Y - np.column_stack(analyse(P0, f, d["fit"], censor))
        ok = np.isfinite(Y).all(1)
        r = place(Y[ok][None], None if x is None else x[ok][None], rng)
        out[name] = dict({k: v[0] for k, v in r.items()}, o_a=o[0], o_b=o[1], kept=ok.mean())
    return out


def pipeline_cells(scale):
    return [dict(name=k, lam=lam, lam_star=ls, spectra=sp, reps=max(2, int(d["reps"] * scale)))
            for k, d in PIPE.items() for sp in SPECTRA
            for lam in (0.0, 0.5, 1.0) for ls in PIPE_LAM_STARS]


def run_pipeline_part(c, reps):
    d = PIPE[c["name"]]
    return [one_dataset(d, c["lam"], c["lam_star"], SPECTRA[c["spectra"]],
                        rng_for("pipeline", cell_key(c), j)) for j in reps]


def finish_pipeline(c, parts, censor):
    rows = [r[censor] for p in parts for r in p]
    r = {k: np.array([q[k] for q in rows]) for k in rows[0]}
    sa, sb = r["s_a"].mean(), r["s_b"].mean()
    return dict(c, key=cell_key(c), n=PIPE[c["name"]]["n"], design=PIPE[c["name"]]["design"],
                censor=censor, **summarise(r, c["lam_star"]), lam_star_pooled=sa / sb,
                lam_star_oracle=r["o_a"].mean() / r["o_b"].mean(),
                s_a=sa, s_b=sb, s_a_oracle=r["o_a"].mean(), s_b_oracle=r["o_b"].mean(),
                kept=r["kept"].mean())


# ------------------------------------------------------------------- checks
def check():
    """The fast code against the code used for the real data."""
    from ap_models import fit_aperiodic
    from lambda_curve import band_power, effect_curve, peak_frequency
    rng = np.random.default_rng(1)
    # spectra: mean of the synthesis against its target, then fit and band power
    f, P = welch_batch(lambda g: np.tile(20 * g ** -2.0 + 3 * np.exp(-0.5 * ((g - 10) / 1.2) ** 2),
                                         (400, 1)), 400, 60.0, rng)
    s = (f >= 2) & (f <= 55)
    target = 20 * f ** -2.0 + 3 * np.exp(-0.5 * ((f - 10) / 1.2) ** 2)
    print(f"synthesis: mean |log10 PSD error| {np.abs(np.log10(P.mean(0) / target))[s].mean():.4f}")
    n = 60
    f, P = spectra(rng.normal(1.5, 1, n), rng.normal(0.4, 0.8, n), rng.normal(2, 0.4, n),
                   rng.normal(10, 0.8, n), (0.35, 0.25), 60.0, rng)
    la, lb = analyse(P, f, (2.0, 55.0))
    ref = []
    for p in P:
        iaf = peak_frequency(p[s], f[s])
        r = band_power(p, f, (iaf - 2, iaf + 2))
        ref.append((np.log(r["a"]) if r["a"] > 0 else np.nan, np.log(r["b"])))
    ref = np.array(ref)
    print(f"spectra to ln a, ln b: max difference from lambda_curve.band_power "
          f"{np.nanmax(np.abs(la - ref[:, 0])):.1e}, {np.max(np.abs(lb - ref[:, 1])):.1e}; "
          f"same a <= 0: {np.array_equal(np.isnan(la), np.isnan(ref[:, 0]))}")
    keep = s & ((f < 6) | (f > 16))
    lev, chi = fit_power_law(P[:, keep], f[keep])
    dev = lambda b, x, p: np.sum(b - x * np.log(f[keep]) + p[keep] * np.exp(-b) * f[keep] ** x)
    worse = max(dev(lev[i], chi[i], P[i]) - fit_aperiodic(P[i][keep], f[keep], model="fixed")["dev"]
                for i in range(n))
    print(f"fit: largest excess deviance over ap_models.fit_aperiodic {worse:.1e}")
    # placement: estimates exactly, P and HDI up to Monte Carlo error
    for nn, paired in ((14, True), (200, False)):
        Y, x = draw_inference(8, nn, paired, 0.5, 0.6, 1.2, 0.8, 0.5, "gaussian", rng)
        g = place(Y, x, rng, nboot=20000)
        dl, dp, dh, same = [], [], [], []
        for i in range(8):
            e = effect_curve(Y[i, :, 0], Y[i, :, 1], None if paired else x[i], nboot=20000,
                             rng=np.random.default_rng(i))
            cls = "inside" if g["inside"][i] else "outside" if g["outside"][i] else "undetermined"
            same.append(cls == e["placement"])
            dl.append(abs(e["lam_star"] - g["lam"][i]))
            dp.append(abs(e["p_cross_in_01"] - g["p"][i]))
            dh.append(max(abs(e["hdi"][0] - g["hdi_lo"][i]), abs(e["hdi"][1] - g["hdi_hi"][i]))
                      / (e["hdi"][1] - e["hdi"][0]))
        print(f"placement, n = {nn}, {'paired' if paired else 'regression'}: max difference from "
              f"effect_curve: lambda* {max(dl):.1e}, P {max(dp):.3f}, HDI {max(dh):.3f} of its width; "
              f"same placement in {sum(same)} of 8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", nargs="?", choices=("inference", "pipeline"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reps", type=int, default=4000, help="data sets per inference cell (half as many for n >= 1000)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the pipeline repetitions")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.check:
        check()
        return
    if a.part is None:
        ap.error("give inference or pipeline, or --check")
    out = a.out or os.path.join(RES, f"sim_crossover_{a.part}.csv")
    cells = inference_cells() if a.part == "inference" else pipeline_cells(a.scale)
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    if len(done) and a.part == "inference" and (done.reps.max() != a.reps):
        ap.error(f"{out} has another number of repetitions; move it or pass --out")
    rows = done.to_dict("records")
    have = {r["key"] for r in rows}
    todo = [c for c in cells if cell_key(c) not in have]
    print(f"{len(cells)} cells, {len(todo)} to run", flush=True)
    t0 = time.time()
    step = 48 if a.part == "inference" else 6
    with parallel_config(backend="loky", n_jobs=a.workers, inner_max_num_threads=1):
        for i in range(0, len(todo), step):
            block = todo[i:i + step]
            if a.part == "inference":
                rows += Parallel()(delayed(run_inference)(c, a.reps) for c in block)
            else:
                jobs = [(k, list(js)) for k, c in enumerate(block)
                        for js in np.array_split(range(c["reps"]), min(c["reps"], 2 * a.workers))]
                got = Parallel()(delayed(run_pipeline_part)(block[k], js) for k, js in jobs)
                rows += [finish_pipeline(c, [g for (k, _), g in zip(jobs, got) if k == m], w)
                         for m, c in enumerate(block) for w in CENSORS]
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{i + len(block)}/{len(todo)} cells, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
