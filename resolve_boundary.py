"""Settles audit verdicts that depend on the random draw of bootstrap replicates.

Every interval with a limit within 0.003 of 0.90 is recomputed with 1,000,000 replicates of the same bootstrap
(NIH calibration and test resampled by patient, VinDr images individually, threshold recomputed each time). The
verdicts and every table derived from them are then updated. Added after the 10,000- and 40,000-replicate analyses
disagreed on a few verdicts.

Run from the project folder, after analysis_rerun.py:  python -I PJR_revision_2026-12-25/analysis/resolve_boundary.py
The 40,000-replicate file is kept as results/coverage_per_run_40k.csv.
"""
import csv, math, os, shutil
import numpy as np

ROOT = "PJR_revision_2026-12-25"
RES = os.path.join(ROOT, "results")
ALPHA, B, CHUNK, BAND = 0.10, 1_000_000, 20_000, 0.003
F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Effusion", "Infiltration", "Nodule/Mass",
     "Pleural thickening", "Pneumothorax", "Fibrosis"]
NAME = {"densenet121": "DenseNet121", "convnext_tiny": "ConvNeXtTiny"}
SEEDR = [f"split1_seed{k}" for k in range(1, 11)]


def path(arch, run):
    if run.startswith("split1_"):
        return os.path.join(ROOT, "rerun_outputs", "predictions", f"{NAME[arch]}_seed{int(run.split('seed')[1]):02d}_scores.npz")
    n = int(run.split("seed")[1])
    return os.path.join(ROOT, "rerun_outputs", "predictions", f"{NAME[arch]}_split{n}_seed{n:02d}_scores.npz")


pats = np.load(os.path.join("paper_inputs", "nih_patients.npz"))


def bootstrap(arch, run, domain, labels, j, rng):
    d = np.load(path(arch, run))
    split = run.split("_")[0]
    # calibration: patient resample restricted to the patients that hold a positive image
    pos = d["Yc"][:, j] == 1
    units = np.unique(pats[f"{split}_cal"], return_inverse=True)[1]
    n_units = units.max() + 1
    s = d["Sc"][pos, j].astype(np.float64)
    order = np.argsort(s, kind="stable")
    s, owner = s[order], units[pos][order]
    held, owner = np.unique(owner, return_inverse=True)
    p_cal = np.append(np.full(len(held), 1 / n_units), 1 - len(held) / n_units)
    # evaluation set
    if domain == "nih":
        S, Y = d["St"][:, j], d["Yt"][:, j]
        ev_units = np.unique(pats[f"{split}_test"], return_inverse=True)[1]
    else:
        S, Y = d["Sg"][:, j], d["Yg_" + labels][:, j]
        ev_units = np.arange(len(S))
    ev_n = ev_units.max() + 1
    ev_pos = Y == 1
    ev_s, ev_owner = S[ev_pos].astype(np.float64), np.unique(ev_units[ev_pos], return_inverse=True)[1]
    out = np.empty(B)
    for c0 in range(0, B, CHUNK):
        b = min(CHUNK, B - c0)
        w = rng.multinomial(n_units, p_cal, size=b)[:, owner].astype(np.int32)
        cum = np.cumsum(w, axis=1)
        k = np.floor(ALPHA * (cum[:, -1] + 1)).astype(np.int32)
        t = s[np.minimum((cum < k[:, None]).sum(1), len(s) - 1)]
        t[k < 1] = -np.inf
        # evaluation resample, independent of calibration: patients with equal (below, total) counts are exchangeable
        cov = np.empty(b)
        for value in np.unique(t):
            rows = np.where(t == value)[0]
            below = np.bincount(ev_owner, weights=ev_s < value).astype(np.int64)
            total = np.bincount(ev_owner).astype(np.int64)
            sig, counts = np.unique(np.stack([below, total], axis=1), axis=0, return_counts=True)
            p = np.append(counts / ev_n, max(0.0, 1 - counts.sum() / ev_n))
            draws = rng.multinomial(ev_n, p, size=len(rows))[:, :-1]
            tot = draws @ sig[:, 1]
            cov[rows] = (tot - draws @ sig[:, 0]) / np.maximum(tot, 1)
        out[c0:c0 + b] = cov
    return out


def read(name):
    return list(csv.DictReader(open(os.path.join(RES, name))))


def write(name, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    kept = os.path.join(RES, "coverage_per_run_40k.csv")
    if not os.path.exists(kept):
        shutil.copy(os.path.join(RES, "coverage_per_run.csv"), kept)
    points = read("coverage_per_run_40k.csv")
    near = [p for p in points if min(abs(float(p["lo"]) - 0.9), abs(float(p["hi"]) - 0.9)) < BAND]
    print(len(near), "intervals with a limit within", BAND, "of 0.90")
    rng = np.random.default_rng(20261225)
    log = []
    for p in near:
        x = bootstrap(p["arch"], p["run"], p["domain"], p["labels"], F.index(p["finding"]), rng)
        lo, hi = np.percentile(x, [2.5, 97.5])
        verdict = "under" if hi < 1 - ALPHA else "over" if lo > 1 - ALPHA else "consistent"
        # agreement with the 40,000-replicate limits checks this implementation
        assert abs(lo - float(p["lo"])) < 0.02 and abs(hi - float(p["hi"])) < 0.02, (p, lo, hi)
        share = (x <= 0.9).mean() if abs(float(p["lo"]) - 0.9) < abs(float(p["hi"]) - 0.9) else (x >= 0.9).mean()
        log.append(dict(arch=p["arch"], run=p["run"], domain=p["domain"], labels=p["labels"], finding=p["finding"],
                        lo_40k=p["lo"], hi_40k=p["hi"], verdict_40k=p["verdict"], lo=float(lo), hi=float(hi), verdict=verdict,
                        share_beyond_090=float(share), still_within_mc_error=bool(abs(share - 0.025) < 3 * math.sqrt(0.025 * 0.975 / B))))
        print(f"{p['arch']:14s} {p['run']:13s} {p['labels']:9s} {p['finding']:18s} lo {lo:.5f} hi {hi:.5f} {p['verdict']} -> {verdict} (share {share:.5f})", flush=True)
        p.update(lo=float(lo), hi=float(hi), verdict=verdict)
    write("boundary_verdicts.csv", log)
    write("coverage_per_run.csv", points)

    # ---- tables derived from the verdicts
    P = {(p["arch"], p["run"], p["domain"], p["labels"], p["finding"]): p for p in points}
    stab = read("stability_by_finding.csv")
    split_runs = ["split1_seed1", "split2_seed2", "split3_seed3"]
    for s in stab:
        runs = SEEDR if s["experiment"] == "seed" else split_runs
        ld = "nih" if s["domain"] == "nih" else "majority"
        vs = [P[s["arch"], r, s["domain"], ld, s["finding"]]["verdict"] for r in runs]
        s["verdicts"] = " ".join(vs)
        s["verdict_changes"] = len(set(vs)) > 1
        s["under_status_changes"] = len({v == "under" for v in vs}) > 1
        s.update({f"n_{k}": vs.count(k) for k in ("under", "consistent", "over")})
        s["dissent"] = len(vs) - max(vs.count(k) for k in set(vs))
    write("stability_by_finding.csv", stab)
    overview = read("stability_overview.csv")
    for o in overview:
        q = [s for s in stab if (s["arch"], s["experiment"], s["domain"]) == (o["arch"], o["experiment"], o["domain"])]
        o["findings_verdict_changes"] = sum(s["verdict_changes"] is True or s["verdict_changes"] == "True" for s in q)
        o["findings_under_status_changes"] = sum(s["under_status_changes"] is True or s["under_status_changes"] == "True" for s in q)
        o["findings_seed_dependent"] = sum(int(s["dissent"]) >= 2 for s in q)
        o["nonconsistent_verdicts"] = sum(v != "consistent" for s in q for v in s["verdicts"].split())
    write("stability_overview.csv", overview)
    refs = read("reference_standards.csv")
    for r in refs:
        vs = [P[r["arch"], run, "vindr", r["labels"], r["finding"]]["verdict"] for run in SEEDR]
        r["n_under"], r["n_over"] = vs.count("under"), vs.count("over")
    write("reference_standards.csv", refs)
    for a in NAME:
        for dom, ld in (("nih", "nih"), ("vindr", "majority")):
            v = [P[a, r, dom, ld, f]["verdict"] for r in SEEDR for f in F]
            print(f"{a:14s} {dom:5s} not consistent {90 - v.count('consistent')}/90  under {v.count('under')} over {v.count('over')}")


if __name__ == "__main__":
    main()
