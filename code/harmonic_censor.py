"""Do the age crossovers change when the alpha harmonic is kept out of the fit?

The primary backgrounds leave 6-16 Hz out of the fit, so an alpha harmonic
near 20 Hz stays in, raises the background and can pull lambda* towards 1
(sim_crossover_check.py). Here the seven age claims (HBN eyes closed and eyes
open, Dortmund eyes closed and eyes open, LEMON, VitalDB propofol and
sevoflurane) are run with 6-25 Hz left out, everything else as in the primary
analysis: power law, the same fit range, the same alpha band (individual alpha
frequency +/- 2 Hz, from the primary tables), quality control, covariates and
seeds. The refitted primary background is compared with the tables first.

The participants can differ, because those with a <= 0 are dropped under each
background; n_both and shift use the participants kept under both, with a
pairs-bootstrap interval (2,000 resamples) for the change in lambda*.

Usage: python harmonic_censor.py [--eeg DIR] [--workers 8]
  --eeg  folder with hbn_psd, dortmund_psd, lemon_psd and vitaldb_psd
Writes results/harmonic_censor.csv (group level). The refits are local data.
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import aging_lambda as AL
import breadth_summary as BS
import hbn_kp as HK
import vitaldb_lambda as VL
from lambda_curve import _coef, band_power, effect_curve

WINDOWS = {"6-16": ((6.0, 16.0),), "6-25": ((6.0, 25.0),)}
_IAF = {}


def set_iaf(d):
    _IAF.update(d)


def powers(P, f, iaf, fit):
    """{a, b} in the alpha band with each censor window, as columns."""
    cf = iaf if np.isfinite(iaf) else 10.0
    out = {}
    for w, censor in WINDOWS.items():
        r = band_power(P, f, (cf - 2, cf + 2), fit, censor, "fixed")
        out[f"a_{w}"], out[f"b_{w}"] = (np.nan, np.nan) if r is None else (r["a"], r["b"])
    return out


def one(job):
    path, study = job
    if study == "vitaldb":
        d = np.load(path, allow_pickle=True)
        k = float(d["caseid"])
        if ("vitaldb", k) not in _IAF:
            return []
        return [dict(study=study, key=k, **powers(d["full"].astype(float).mean(0),
                                                  d["freqs"].astype(float), _IAF["vitaldb", k], VL.FIT))]
    if study == "hbn":
        d = np.load(path, allow_pickle=True)
        sub = str(d["subject"])
        if ("hbn", sub) not in _IAF:
            return []
        ch = [str(c) for c in d["ch_names"]]
        ix = [ch.index(c) for c in HK.ROI if c in ch]
        return [dict(study=study, key=sub, cond=c, **powers(d[c][ix].astype(float).mean(0),
                     d["freqs"].astype(float), _IAF["hbn", sub], HK.FIT_RANGE)) for c in ("ec", "eo")]
    out = []
    for meta, cond, split, P, f, *_ in AL.records(path, study):
        k = (study, meta["subject"], meta["session"])
        if split == "full" and cond in ("ec_pre", "eo_pre", "ec") and k in _IAF:
            out.append(dict(study=study, key=meta["subject"], cond=cond,
                            **powers(P, f, _IAF[k], AL.FIT)))
    return out


def samples(T):
    """{claim: table with a and b per window, the primary a and b, x and covariates}."""
    out = {}
    H = pd.read_csv(os.path.join(RES, "hbn_kp_fits.csv"))
    H = H[(H.model == "fixed") & (H.window == "censor 6-16") & (H.band == "alpha") & (H.split == "full")]
    ok = pd.read_csv(os.path.join(RES, "hbn_qc_flags.csv"), index_col=0).query("qc_ok").index
    age = BS.hbn_ages()
    for c, lab in (("ec", "eyes closed"), ("eo", "eyes open")):
        D = H[(H.cond == c) & H.subject.isin(ok)].merge(T[(T.study == "hbn") & (T.cond == c)],
                                                       left_on="subject", right_on="key")
        out[f"alpha changes with age, {lab}"] = D.assign(x=D.subject.map(age)).dropna(subset=["x"]), []
    A = pd.read_csv(os.path.join(RES, "aging_bandpower.csv"))
    A = A[(A.split == "full") & (A.model == "fixed") & ~A.bad & (A.session == 1)]
    A = A.assign(male=(A.sex == "M").astype(float))
    for (contrast, claim, *_), c in zip(BS.AGING, ("ec_pre", "eo_pre", "ec")):
        s = contrast.split("-")[0]
        D = A[(A.study == s) & (A.cond == c) & np.isfinite(A.age)].merge(
            T[(T.study == s) & (T.cond == c)], left_on="subject", right_on="key")
        out[claim] = D.assign(x=D.age if s == "dortmund" else (D.age > 45).astype(float)), ["male"]
    V = pd.read_csv(os.path.join(RES, "vitaldb_cases.csv"))
    V = V.assign(male=(V.sex == "M").astype(float), a=V.a_iaf_fixed, b=V.b_iaf_fixed, x=V.age / 10)
    for agent, dose in (("propofol", "ppf_ce"), ("sevoflurane", "sevo_et")):
        D = V[V.keep & (V.agent == agent)].merge(T[T.study == "vitaldb"], left_on="caseid", right_on="key")
        out[f"frontal alpha falls with age under {agent}"] = D, ["male", "rftn_ce", dose]
    return out


def crossovers(D, cov, w, idx):
    X = np.column_stack([np.ones(len(D)), D.x, *(D[c] for c in cov)])[idx]
    s = _coef(np.log(D[[f"a_{w}", f"b_{w}"]].to_numpy())[idx], X)
    return s[0] / s[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eeg", default=os.environ.get("EEG_DATA", "eeg_data"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    iaf = {("hbn", r.subject): r.iaf for r in pd.read_csv(os.path.join(RES, "hbn_kp_fits.csv"),
           usecols=["subject", "iaf"]).drop_duplicates("subject").itertuples()}
    A = pd.read_csv(os.path.join(RES, "aging_bandpower.csv")).drop_duplicates(["study", "subject", "session"])
    iaf.update({(r.study, str(r.subject), r.session): r.iaf for r in A[A.session == 1].itertuples()})
    iaf.update({("vitaldb", float(r.caseid)): r.iaf
                for r in pd.read_csv(os.path.join(RES, "vitaldb_cases.csv")).query("keep").itertuples()})
    jobs = [(p, s) for s in ("hbn", "dortmund", "lemon", "vitaldb")
            for p in sorted(glob.glob(os.path.join(a.eeg, f"{s}_psd", "*.npz")))
            if " " not in os.path.basename(p)]          # skips a cloud drive's duplicate copies
    with Pool(a.workers, initializer=set_iaf, initargs=(iaf,)) as pool:
        T = pd.DataFrame([r for rs in pool.imap_unordered(one, jobs, chunksize=8) for r in rs])
    rows = []
    for claim, (D, cov) in samples(T).items():
        err = max(np.nanmax(np.abs(D[f"{v}_6-16"] / D[v] - 1)) for v in ("a", "b"))
        print(f"{claim}: {len(D)} spectra, refit vs table {err:.1e}", flush=True)
        both = D[(D["a_6-16"] > 0) & (D["a_6-25"] > 0)]
        rng = np.random.default_rng(0)
        shift = [crossovers(both, cov, "6-25", i) - crossovers(both, cov, "6-16", i)
                 for i in (rng.integers(0, len(both), len(both)) for _ in range(2000))]
        full = np.arange(len(both))
        for w in WINDOWS:
            S = D[D[f"a_{w}"] > 0]
            r = effect_curve(np.log(S[f"a_{w}"]), np.log(S[f"b_{w}"]), x=S.x,
                             covariates=S[cov].to_numpy() if cov else None, rng=np.random.default_rng(0))
            c = r["curve"]
            rows.append(dict(claim=claim, censor=w, n=r["n"], s_a=r["s_a"], s_b=r["s_b"],
                             s_b_lo=r["s_b_ci"][0], s_b_hi=r["s_b_ci"][1], lam_star=r["lam_star"],
                             lam_star_bounded=r["lam_star_bounded"], hdi_lo=r["hdi"][0], hdi_hi=r["hdi"][1],
                             lam0=c[0][0], lam0_lo=c[0][1], lam0_hi=c[0][2],
                             lam1=c[-1][0], lam1_lo=c[-1][1], lam1_hi=c[-1][2], **BS.ends90(r),
                             p_cross_in_01=r["p_cross_in_01"], placement=r["placement"],
                             n_both=len(both), lam_star_both=crossovers(both, cov, w, full),
                             shift=np.diff([crossovers(both, cov, k, full) for k in WINDOWS])[0],
                             shift_lo=np.percentile(shift, 2.5), shift_hi=np.percentile(shift, 97.5)))
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(RES, "harmonic_censor.csv"), index=False)
    pd.set_option("display.width", 250)
    print(O[["claim", "censor", "n", "lam0", "lam1", "lam_star", "hdi_lo", "hdi_hi", "lam_star_bounded",
             "placement", "n_both", "shift", "shift_lo", "shift_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
