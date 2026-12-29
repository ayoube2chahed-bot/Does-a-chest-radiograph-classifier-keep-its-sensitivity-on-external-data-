"""GENERATED from code/revision_analysis.py by build_rerun_analysis.py. Do not edit.

Changes with respect to the original, and nothing else:
  1. The seed experiment (split 1, seeds 1-10) reads the predictions of the fixed-environment rerun.
     The two split-experiment runs (splits 2 and 3) were not part of the rerun and are read from run4 as before.
  2. 40,000 bootstrap replicates instead of 10,000 (stated in 04_FIXED_ENVIRONMENT_RERUN_PROTOCOL.md).
  3. Exact weighted conformal prediction for every run that stored domain-classifier probabilities
     (all ten seeds of the rerun; before, seeds 5-10 only).
  4. Results go to PJR_revision_2026-12-25/results.
"""
import csv, json, math, os
from itertools import combinations
import numpy as np

ALPHA = 0.10
B = 40000          # bootstrap replicates for coverage
B_AUC = 1000       # bootstrap replicates for AUROC
DRAWS = 1000       # local recalibration draws
OUT = os.path.join("PJR_revision_2026-12-25", "results")
FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Effusion", "Infiltration",
            "Nodule/Mass", "Pleural thickening", "Pneumothorax", "Fibrosis"]
ARCHS = ["densenet121", "convnext_tiny"]
DEFS = ["any", "single", "majority", "unanimous"]
RERUN = "PJR_revision_2026-12-25/rerun_outputs/predictions"
_NAME = {"densenet121": "DenseNet121", "convnext_tiny": "ConvNeXtTiny"}


class _Path(str):
    """str.format(a=...) gives the file name with the rerun's spelling of the architecture"""
    def format(self, a):
        return str.format(self, a=_NAME[a])


RUNS = {
    **{f"split1_seed{k}": (_Path(f"{RERUN}/{{a}}_seed{k:02d}_scores.npz"), 1, k) for k in range(1, 11)},
    "split2_seed2": (_Path(f"{RERUN}/{{a}}_split2_seed02_scores.npz"), 2, 2),
    "split3_seed3": (_Path(f"{RERUN}/{{a}}_split3_seed03_scores.npz"), 3, 3),
}
SEED_RUNS = [f"split1_seed{k}" for k in range(1, 11)]
FIRST_RUNS, NEW_RUNS = SEED_RUNS[:4], SEED_RUNS[4:]     # claim formed on the first four; the other six check it
SPLIT_RUNS = ["split1_seed1", "split2_seed2", "split3_seed3"]
PATIENTS = os.path.join("paper_inputs", "nih_patients.npz")


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def threshold(pos_scores, alpha=ALPHA):
    """class-conditional split-conformal threshold: flag if score >= t"""
    k = int(math.floor(alpha * (len(pos_scores) + 1)))
    return -np.inf if k < 1 else float(np.partition(pos_scores, k - 1)[k - 1])


def auroc(score, y):
    neg = np.sort(score[y == 0])
    pos = score[y == 1]
    return float((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / 2 / len(neg))


def cluster_counts(rng, unit_of_image, b):
    """b bootstrap resamples of the units (patients or images) -> b x n_images integer weights"""
    n_units = int(unit_of_image.max()) + 1
    out = np.empty((b, len(unit_of_image)), np.int16)
    for i in range(b):
        out[i] = np.bincount(rng.integers(n_units, size=n_units), minlength=n_units)[unit_of_image]
    return out


def boot_threshold(scores_pos, weights_pos):
    """thresholds for every bootstrap calibration set"""
    order = np.argsort(scores_pos, kind="stable")
    s = scores_pos[order].astype(np.float64)
    cum = np.cumsum(weights_pos[:, order], axis=1, dtype=np.int32)
    k = np.floor(ALPHA * (cum[:, -1] + 1)).astype(np.int32)
    idx = (cum < k[:, None]).sum(1)
    t = s[np.minimum(idx, len(s) - 1)]
    t[k < 1] = -np.inf
    return t


def boot_coverage(scores_pos, weights_pos, t):
    order = np.argsort(scores_pos, kind="stable")
    s = scores_pos[order].astype(np.float64)
    cum = np.cumsum(weights_pos[:, order], axis=1, dtype=np.int32)
    m = np.searchsorted(s, t, side="left")               # positives below the threshold
    below = np.where(m > 0, cum[np.arange(len(t)), np.maximum(m - 1, 0)], 0)
    total = np.maximum(cum[:, -1], 1)
    return (total - below) / total


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank_, i in enumerate(order):
        running = max(running, (len(p) - rank_) * p[i])
        adj[i] = min(1.0, running)
    return adj


def normal_p(diff, se):
    if se == 0:
        return 1.0 if diff == 0 else 0.0
    return math.erfc(abs(diff) / se / math.sqrt(2))


def wilson(k, n, z=1.959964):
    ph = k / n
    mid = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def mcnemar_exact(b, c):
    """two-sided exact McNemar test from the two discordant counts"""
    n = b + c
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(min(b, c) + 1)]
    return min(1.0, 2 * sum(math.exp(v) for v in logs))


def domain_weights(d):
    """importance weights from the saved domain-classifier probabilities (same clipping and truncation as on Kaggle)"""
    n_src, m, n_vin = len(d["dom_p_cal"]), int(d["dom_n_vin_fit"]), len(d["dom_p_vin"])
    odds = lambda p: np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)) * (n_src / m)
    raw_cal, raw_vin = odds(d["dom_p_cal"]), odds(d["dom_p_vin"])
    cap = np.percentile(raw_cal, 99)
    w_cal, w_vin = np.minimum(raw_cal, cap), np.minimum(raw_vin, cap)
    used = np.random.default_rng(1).choice(n_vin, m, replace=False)        # the images the classifier was fitted on
    return w_cal, w_vin, float(w_vin[used].mean()), raw_cal, raw_vin


def approx_threshold(s_pos, w_pos, w_test):
    """the rule used on Kaggle: one threshold, mean external weight"""
    o = np.argsort(s_pos)
    ok = np.where(np.cumsum(w_pos[o]) <= ALPHA * (w_pos.sum() + w_test))[0]
    return -np.inf if len(ok) == 0 else float(s_pos[o][ok[-1]])


def exact_flags(s_pos, w_pos, s_eval, w_eval):
    """weighted conformal prediction (Tibshirani et al. 2019): flag image x when its weighted p-value exceeds alpha"""
    o = np.argsort(s_pos, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(w_pos[o])])
    at_or_below = cum[np.searchsorted(s_pos[o], s_eval, "right")]
    return at_or_below + w_eval > ALPHA * (cum[-1] + w_eval)


def load():
    data = {a: {r: dict(np.load(p.format(a=a), allow_pickle=False)) for r, (p, _, _) in RUNS.items()} for a in ARCHS}
    ref = data["densenet121"]["split1_seed1"]
    for a in ARCHS:
        for r, (_, split, _) in RUNS.items():
            d = data[a][r]
            assert np.array_equal(d["ids"], ref["ids"]), "VinDr images differ between runs"
            assert np.array_equal(d["Yg_majority"], ref["Yg_majority"])
            if split == 1:
                assert np.array_equal(d["Yc"], ref["Yc"]) and np.array_equal(d["Yt"], ref["Yt"])
    return data


def nih_units(data):
    """resampling unit of every NIH calibration and test image, per split"""
    units, level = {}, "image"
    pats = np.load(PATIENTS) if os.path.exists(PATIENTS) else None
    for split in (1, 2, 3):
        run = next(r for r, (_, s, _) in RUNS.items() if s == split)
        d = data["densenet121"][run]
        for part, ykey in (("cal", "Yc"), ("test", "Yt")):
            if pats is None:
                units[split, part] = np.arange(len(d[ykey]))
            else:
                assert np.array_equal(pats[f"split{split}_{part}_Y"], d[ykey]), "patient file does not match the score files"
                units[split, part] = np.unique(pats[f"split{split}_{part}"], return_inverse=True)[1]
                level = "patient"
    return units, level


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    units, level = nih_units(data)
    ref = data["densenet121"]["split1_seed1"]
    nv = len(ref["ids"])
    print("NIH bootstrap unit:", level)

    # ---------------- point estimates
    points, thr = [], {}
    for a in ARCHS:
        for r, (_, split, seed) in RUNS.items():
            d = data[a][r]
            for j, name in enumerate(FINDINGS):
                t = threshold(d["Sc"][d["Yc"][:, j] == 1, j])
                thr[a, r, j] = t
                for dom, ld, S, Y in [("nih", "nih", d["St"], d["Yt"])] + [("vindr", x, d["Sg"], d["Yg_" + x]) for x in DEFS]:
                    s, y = S[:, j], Y[:, j]
                    points.append(dict(arch=a, run=r, split=split, seed=seed, domain=dom, labels=ld, finding=name,
                                       n_cal_pos=int(d["Yc"][:, j].sum()), n_eval_pos=int(y.sum()), threshold=t,
                                       coverage=float((s[y == 1] >= t).mean()), fpr=float((s[y == 0] >= t).mean()),
                                       auroc=auroc(s, y),
                                       fpr_at_local90=float((s[y == 0] >= threshold(s[y == 1])).mean())))
    P = {(p["arch"], p["run"], p["domain"], p["labels"], p["finding"]): p for p in points}

    # ---------------- paired bootstrap of coverage
    rng = np.random.default_rng(20261224)
    wv = cluster_counts(rng, np.arange(nv), B)
    weights = {(s, part): cluster_counts(rng, units[s, part], B) for s in (1, 2, 3) for part in ("cal", "test")}
    boot = {}
    for a in ARCHS:
        for r, (_, split, _) in RUNS.items():
            d = data[a][r]
            for j, name in enumerate(FINDINGS):
                ic = d["Yc"][:, j] == 1
                t = boot_threshold(d["Sc"][ic, j], weights[split, "cal"][:, ic])
                it = d["Yt"][:, j] == 1
                boot[a, r, "nih", "nih", name] = boot_coverage(d["St"][it, j], weights[split, "test"][:, it], t)
                for ld in DEFS:
                    iv = d["Yg_" + ld][:, j] == 1
                    boot[a, r, "vindr", ld, name] = boot_coverage(d["Sg"][iv, j], wv[:, iv], t)
        print("bootstrap done:", a)
    for p in points:
        x = boot[p["arch"], p["run"], p["domain"], p["labels"], p["finding"]]
        lo, hi = np.percentile(x, [2.5, 97.5])
        p.update(lo=float(lo), hi=float(hi), se=float(x.std(ddof=1)),
                 verdict="under" if hi < 1 - ALPHA else "over" if lo > 1 - ALPHA else "consistent")
    # same question conditional on the calibration set: model and thresholds fixed, only the audit sample varies
    flags = {}
    for p in points:
        d = data[p["arch"]][p["run"]]
        j = FINDINGS.index(p["finding"])
        S, Y = (d["St"], d["Yt"]) if p["domain"] == "nih" else (d["Sg"], d["Yg_" + p["labels"]])
        hit = S[Y[:, j] == 1, j] >= p["threshold"]
        flags[p["arch"], p["run"], p["domain"], p["labels"], p["finding"]] = hit
        lo, hi = wilson(int(hit.sum()), len(hit))
        p.update(lo_fixed=lo, hi_fixed=hi,
                 verdict_fixed="under" if hi < 1 - ALPHA else "over" if lo > 1 - ALPHA else "consistent")
    write("coverage_per_run.csv", points)

    # exact in-domain reference: coverage of a split-conformal threshold is Beta(n+1-k, k) over calibration draws
    theory = []
    for j, name in enumerate(FINDINGS):
        n = int(ref["Yc"][:, j].sum())
        k = int(math.floor(ALPHA * (n + 1)))
        a_, b_ = n + 1 - k, k
        theory.append(dict(finding=name, n_cal_pos=n, expected_coverage=a_ / (a_ + b_),
                           sd_over_calibration_sets=math.sqrt(a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1)))))
    write("theory_in_domain.csv", theory)

    # ---------------- differences between trainings (paired)
    pairs = []
    for a in ARCHS:
        for exp, runs in (("seed", SEED_RUNS), ("split", SPLIT_RUNS)):
            for dom, ld in (("nih", "nih"), ("vindr", "majority")):
                fam = []
                for name in FINDINGS:
                    for x, y in combinations(runs, 2):
                        diff = P[a, y, dom, ld, name]["coverage"] - P[a, x, dom, ld, name]["coverage"]
                        se = float((boot[a, y, dom, ld, name] - boot[a, x, dom, ld, name]).std(ddof=1))
                        lo, hi = np.percentile(boot[a, y, dom, ld, name] - boot[a, x, dom, ld, name], [2.5, 97.5])
                        fam.append(dict(arch=a, experiment=exp, domain=dom, finding=name, run_a=x, run_b=y, diff=diff,
                                        se=se, lo=float(lo), hi=float(hi), p=normal_p(diff, se)))
                for f in fam:
                    x = flags[a, f["run_a"], dom, ld, f["finding"]]
                    y = flags[a, f["run_b"], dom, ld, f["finding"]]
                    if dom == "vindr" or RUNS[f["run_a"]][1] == RUNS[f["run_b"]][1]:      # same images: paired test
                        f["p_fixed"] = mcnemar_exact(int((x & ~y).sum()), int((~x & y).sum()))
                    else:                                                                 # different NIH test sets
                        v = x.mean() * (1 - x.mean()) / len(x) + y.mean() * (1 - y.mean()) / len(y)
                        f["p_fixed"] = normal_p(float(y.mean() - x.mean()), math.sqrt(v))
                for f, q in zip(fam, holm(np.array([f["p_fixed"] for f in fam]))):
                    f["p_fixed_holm"] = float(q)
                for deff in (2,):                   # clustering sensitivity: test statistic shrunk by sqrt(2)
                    z = []
                    for f in fam:
                        from statistics import NormalDist
                        pf = max(f["p_fixed"], 1e-300)
                        zz = -NormalDist().inv_cdf(pf / 2) if pf < 1 else 0.0
                        z.append(math.erfc(zz / math.sqrt(deff) / math.sqrt(2)))
                    for f, q in zip(fam, holm(np.array(z))):
                        f["p_fixed_holm_deff2"] = float(q)
                adj = holm(np.array([f["p"] for f in fam]))
                for f, q in zip(fam, adj):
                    f["p_holm"] = float(q)
                    # how far the conclusion survives if the effective sample size were 2 or 4 times smaller
                    for deff in (2, 4):
                        f[f"p_holm_deff{deff}"] = None
                for deff in (2, 4):
                    adj = holm(np.array([normal_p(f["diff"], f["se"] * math.sqrt(deff)) for f in fam]))
                    for f, q in zip(fam, adj):
                        f[f"p_holm_deff{deff}"] = float(q)
                pairs += fam
    write("pairwise_differences.csv", pairs)

    stability = []
    for a in ARCHS:
        for exp, runs in (("seed", SEED_RUNS), ("split", SPLIT_RUNS)):
            for dom, ld in (("nih", "nih"), ("vindr", "majority")):
                for name in FINDINGS:
                    q = [P[a, r, dom, ld, name] for r in runs]
                    c = np.array([x["coverage"] for x in q])
                    pf = [f for f in pairs if (f["arch"], f["experiment"], f["domain"], f["finding"]) == (a, exp, dom, name)]
                    stability.append(dict(arch=a, experiment=exp, domain=dom, finding=name, mean=c.mean(), min=c.min(), max=c.max(),
                                          sd=c.std(ddof=1), mean_se=np.mean([x["se"] for x in q]),
                                          fpr_min=min(x["fpr"] for x in q), fpr_max=max(x["fpr"] for x in q),
                                          auroc_sd=np.std([x["auroc"] for x in q], ddof=1),
                                          local_fpr_sd=np.std([x["fpr_at_local90"] for x in q], ddof=1),
                                          verdicts=" ".join(x["verdict"] for x in q),
                                          verdict_changes=len({x["verdict"] for x in q}) > 1,
                                          under_status_changes=len({x["verdict"] == "under" for x in q}) > 1,
                                          n_pairs=len(pf), n_pairs_sig=sum(f["p_holm"] < 0.05 for f in pf),
                                          max_abs_diff=max(abs(f["diff"]) for f in pf),
                                          verdicts_fixed=" ".join(x["verdict_fixed"] for x in q),
                                          verdict_fixed_changes=len({x["verdict_fixed"] for x in q}) > 1,
                                          n_pairs_fixed_sig=sum(f["p_fixed_holm"] < 0.05 for f in pf)))
                    vs = [x["verdict"] for x in q]
                    stability[-1].update({f"n_{k}": vs.count(k) for k in ("under", "consistent", "over")})
                    stability[-1]["dissent"] = len(vs) - max(vs.count(k) for k in set(vs))
    write("stability_by_finding.csv", stability)

    overview = []
    for a in ARCHS:
        for exp in ("seed", "split"):
            for dom in ("nih", "vindr"):
                s = [x for x in stability if (x["arch"], x["experiment"], x["domain"]) == (a, exp, dom)]
                pf = [f for f in pairs if (f["arch"], f["experiment"], f["domain"]) == (a, exp, dom)]
                rms = lambda key: math.sqrt(np.mean([x[key] ** 2 for x in s]))
                overview.append(dict(arch=a, experiment=exp, domain=dom,
                                     findings_verdict_changes=sum(x["verdict_changes"] for x in s),
                                     findings_under_status_changes=sum(x["under_status_changes"] for x in s),
                                     rms_sd_coverage=rms("sd"), rms_sd_auroc=rms("auroc_sd"), rms_sd_local_fpr=rms("local_fpr_sd"),
                                     mean_abs_pair_diff=float(np.mean([abs(f["diff"]) for f in pf])), n_pairs=len(pf),
                                     pairs_uncorrected=sum(f["p"] < 0.05 for f in pf),
                                     pairs_holm=sum(f["p_holm"] < 0.05 for f in pf),
                                     pairs_holm_deff2=sum(f["p_holm_deff2"] < 0.05 for f in pf),
                                     pairs_holm_deff4=sum(f["p_holm_deff4"] < 0.05 for f in pf),
                                     findings_with_sig_pair=sum(x["n_pairs_sig"] > 0 for x in s),
                                     fixed_findings_verdict_changes=sum(x["verdict_fixed_changes"] for x in s),
                                     fixed_pairs_uncorrected=sum(f["p_fixed"] < 0.05 for f in pf),
                                     fixed_pairs_holm=sum(f["p_fixed_holm"] < 0.05 for f in pf),
                                     fixed_pairs_holm_deff2=sum(f["p_fixed_holm_deff2"] < 0.05 for f in pf),
                                     fixed_findings_with_sig_pair=sum(x["n_pairs_fixed_sig"] > 0 for x in s),
                                     findings_seed_dependent=sum(x["dissent"] >= 2 for x in s),
                                     nonconsistent_verdicts=sum(v != "consistent" for x in s for v in x["verdicts"].split()),
                                     verdicts_total=sum(len(x["verdicts"].split()) for x in s)))
    # is the larger external spread general, or carried by a few findings?
    for o in overview:
        s = [x for x in stability if (x["arch"], x["experiment"], x["domain"]) == (o["arch"], o["experiment"], o["domain"])]
        o["median_sd_coverage"] = float(np.median([x["sd"] for x in s]))
        o["rms_sd_without_atelectasis"] = math.sqrt(np.mean([x["sd"] ** 2 for x in s if x["finding"] != "Atelectasis"]))
        nih = {x["finding"]: x["sd"] for x in stability if (x["arch"], x["experiment"], x["domain"]) == (o["arch"], o["experiment"], "nih")}
        o["findings_sd_above_nih"] = sum(x["sd"] > nih[x["finding"]] for x in s) if o["domain"] == "vindr" else ""
    write("stability_overview.csv", overview)
    for o in overview:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})

    # ---------------- how sure is "the spread between seeds is larger externally"? (same resamples, four seeds fixed)
    ratios = []
    seed_rng = np.random.default_rng(99)
    for a in ARCHS:
        for set_name, runs in (("all ten", SEED_RUNS), ("seeds 1-4", FIRST_RUNS), ("seeds 5-10", NEW_RUNS)):
            picks = seed_rng.integers(len(runs), size=(B, len(runs)))            # seeds resampled, same for both sites
            for label, keep in (("all findings", FINDINGS), ("without atelectasis", [f for f in FINDINGS if f != "Atelectasis"])):
                point, rep_, rep2 = {}, {}, {}
                for dom, ld in (("nih", "nih"), ("vindr", "majority")):
                    M = np.array([[P[a, r, dom, ld, f]["coverage"] for r in runs] for f in keep])
                    point[dom] = math.sqrt(np.mean(M.var(axis=1, ddof=1)))
                    var, var2 = 0.0, 0.0
                    for f in keep:
                        X = np.stack([boot[a, r, dom, ld, f] for r in runs], axis=1)          # replicates x seeds
                        var = var + X.var(axis=1, ddof=1) / len(keep)
                        var2 = var2 + np.take_along_axis(X, picks, axis=1).var(axis=1, ddof=1) / len(keep)
                    rep_[dom], rep2[dom] = np.sqrt(var), np.sqrt(var2)
                lr = np.log(rep_["vindr"] / rep_["nih"])
                pt = math.log(point["vindr"] / point["nih"])
                q_lo, q_hi = np.percentile(lr, [2.5, 97.5])
                s_lo, s_hi = np.percentile(np.log(np.maximum(rep2["vindr"], 1e-9) / np.maximum(rep2["nih"], 1e-9)), [2.5, 97.5])
                ratios.append(dict(arch=a, seeds=set_name, findings=label, rms_sd_nih=point["nih"], rms_sd_vindr=point["vindr"], ratio=math.exp(pt),
                                   percentile_lo=math.exp(q_lo), percentile_hi=math.exp(q_hi), bootstrap_median=math.exp(np.median(lr)),
                                   basic_lo=math.exp(2 * pt - q_hi), basic_hi=math.exp(2 * pt - q_lo),
                                   seed_resampled_lo=math.exp(s_lo), seed_resampled_hi=math.exp(s_hi)))
    write("spread_ratio.csv", ratios)
    for x in ratios:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})

    # ---------------- discrimination (mean of the ten seeds, paired bootstrap of that mean)
    rng = np.random.default_rng(7)
    wa = {"vindr": cluster_counts(rng, np.arange(nv), B_AUC), "nih": cluster_counts(rng, units[1, "test"], B_AUC)}
    aucs = []
    for a in ARCHS:
        for dom, ld, skey, ykey in (("nih", "nih", "St", "Yt"), ("vindr", "majority", "Sg", "Yg_majority")):
            for j, name in enumerate(FINDINGS):
                acc = np.zeros(B_AUC)
                for r in SEED_RUNS:
                    d = data[a][r]
                    s, y = d[skey][:, j], d[ykey][:, j]
                    order = np.argsort(s, kind="stable")
                    ss, yy = s[order], y[order]
                    first = np.searchsorted(ss, ss, "left")
                    last = np.searchsorted(ss, ss, "right")
                    pos = np.where(yy == 1)[0]
                    for c0 in range(0, B_AUC, 100):
                        w = wa[dom][c0:c0 + 100][:, order].astype(np.float64)
                        neg = np.concatenate([np.zeros((len(w), 1)), np.cumsum(w * (yy == 0), axis=1)], axis=1)
                        wp = w[:, pos]
                        num = (wp * (neg[:, first[pos]] + neg[:, last[pos]]) / 2).sum(1)
                        acc[c0:c0 + 100] += num / (wp.sum(1) * neg[:, -1]) / len(SEED_RUNS)
                vals = [P[a, r, dom, ld, name]["auroc"] for r in SEED_RUNS]
                lo, hi = np.percentile(acc, [2.5, 97.5])
                aucs.append(dict(arch=a, domain=dom, finding=name, mean=np.mean(vals), sd_seeds=np.std(vals, ddof=1),
                                 min=min(vals), max=max(vals), lo=float(lo), hi=float(hi)))
        print("auroc done:", a)
    write("auroc.csv", aucs)

    # ---------------- reference standards (mean coverage of the ten seeds, paired bootstrap of that mean)
    refs = []
    for a in ARCHS:
        for ld in DEFS:
            for name in FINDINGS:
                m = np.mean([boot[a, r, "vindr", ld, name] for r in SEED_RUNS], axis=0)
                q = [P[a, r, "vindr", ld, name] for r in SEED_RUNS]
                lo, hi = np.percentile(m, [2.5, 97.5])
                refs.append(dict(arch=a, labels=ld, finding=name, n_pos=q[0]["n_eval_pos"],
                                 coverage=np.mean([x["coverage"] for x in q]), lo=float(lo), hi=float(hi),
                                 fpr=np.mean([x["fpr"] for x in q]), auroc=np.mean([x["auroc"] for x in q]),
                                 n_under=sum(x["verdict"] == "under" for x in q), n_over=sum(x["verdict"] == "over" for x in q)))
    write("reference_standards.csv", refs)

    # ---------------- importance weighting
    # Runs from run4/run5 stored only the coverage computed on Kaggle. The run6 runs stored the domain-classifier
    # probabilities, so the same approximation is rebuilt for them and exact weighted conformal prediction is added.
    cols = ["Atelectasis", "Cardiomegaly", "Consolidation", "Effusion", "Infiltration", "Nodule/Mass", "Pleural thick.",
            "Pneumothorax", "Fibrosis"]
    weighted, ess = [], []
    for a in ARCHS:
        for r, (path, split, seed) in RUNS.items():
            d = data[a][r]
            if "dom_p_cal" in d:
                w_cal, w_vin, w_mean, raw_cal, raw_vin = domain_weights(d)
                for j, name in enumerate(FINDINGS):
                    pos = d["Yc"][:, j] == 1
                    sp, y = d["Sc"][pos, j], d["Yg_majority"][:, j]
                    s_vin = d["Sg"][:, j]
                    flag = s_vin >= approx_threshold(sp, w_cal[pos], w_mean)
                    exact = exact_flags(sp, w_cal[pos], s_vin, w_vin)
                    free = exact_flags(sp, raw_cal[pos], s_vin, raw_vin)
                    weighted.append(dict(arch=a, run=r, finding=name, unweighted=P[a, r, "vindr", "majority", name]["coverage"],
                                         weighted=float(flag[y == 1].mean()), weighted_fpr=float(flag[y == 0].mean()),
                                         exact=float(exact[y == 1].mean()), exact_fpr=float(exact[y == 0].mean()),
                                         exact_untruncated=float(free[y == 1].mean()), exact_untruncated_fpr=float(free[y == 0].mean())))
                ess.append(dict(arch=a, run=r, domain_auroc=float(d["dom_auc"]), ess=float(w_cal.sum() ** 2 / (w_cal ** 2).sum()), n_calibration=len(d["Yc"])))
            else:
                folder = os.path.join(path.split("/")[0], "results", f"seed{seed}", a)
                rows = list(csv.DictReader(open(os.path.join(folder, "coverage_per_label.csv"))))
                sel = {x["setting"]: x for x in rows if float(x["alpha"]) == ALPHA and x["labeldef"] == "majority"}
                for j, name in enumerate(FINDINGS):
                    u = float(sel["source->target"]["cov_" + cols[j]])
                    assert abs(u - P[a, r, "vindr", "majority", name]["coverage"]) < 0.005, "saved run file disagrees with scores"
                    weighted.append(dict(arch=a, run=r, finding=name, unweighted=u, weighted=float(sel["source->target (weighted)"]["cov_" + cols[j]]),
                                         weighted_fpr="", exact="", exact_fpr="", exact_untruncated="", exact_untruncated_fpr=""))
                info = json.load(open(os.path.join(folder, "summary.json")))
                ess.append(dict(arch=a, run=r, domain_auroc=info["domain_auc"], ess=info["ess"], n_calibration=len(d["Yc"])))
    write("importance_weighting.csv", weighted)
    write("importance_weighting_ess.csv", ess)

    # ---------------- local recalibration (ten seeds, identical draws)
    Y = ref["Yg_majority"]
    local = []
    for a in ARCHS:
        S = [data[a][r]["Sg"] for r in SEED_RUNS]
        for n in (200, 500, 1000, 2000, 5000):
            rng = np.random.default_rng(7)
            cov = np.zeros((DRAWS, len(S), 9))
            fpr = np.zeros_like(cov)
            ok = np.zeros((DRAWS, 9), bool)
            for t in range(DRAWS):
                cal = np.zeros(nv, bool)
                cal[rng.choice(nv, n, replace=False)] = True
                for j in range(9):
                    cpos = cal & (Y[:, j] == 1)
                    epos, eneg = ~cal & (Y[:, j] == 1), ~cal & (Y[:, j] == 0)
                    ok[t, j] = cpos.sum() >= 9      # smallest number giving k >= 1 at alpha = 0.10
                    for m, s in enumerate(S):
                        th = threshold(s[cpos, j]) if ok[t, j] else -np.inf
                        cov[t, m, j] = (s[epos, j] >= th).mean()
                        fpr[t, m, j] = (s[eneg, j] >= th).mean()
            for j, name in enumerate(FINDINGS):
                u = ok[:, j]
                c = cov[u, :, j]
                local.append(dict(arch=a, n_local=n, finding=name, positives=int(Y[:, j].sum()),
                                  share_no_threshold=float(1 - u.mean()),
                                  coverage_all_draws=float(cov[:, :, j].mean()), fpr_all_draws=float(fpr[:, :, j].mean()),
                                  coverage=float(c.mean()) if u.any() else float("nan"),
                                  coverage_p05=float(np.percentile(c, 5)) if u.any() else float("nan"),
                                  coverage_p95=float(np.percentile(c, 95)) if u.any() else float("nan"),
                                  fpr=float(fpr[u, :, j].mean()) if u.any() else float("nan"),
                                  sd_seeds=float(math.sqrt(np.mean(c.std(axis=1, ddof=1) ** 2))) if u.any() else float("nan")))
        print("local recalibration done:", a)
    write("local_recalibration.csv", local)

    # ---------------- exploratory: two-model ensembles on disjoint seed pairs
    ens = []
    duos = list(combinations(range(len(SEED_RUNS)), 2))
    partitions = [(p, q) for p, q in combinations(duos, 2) if not set(p) & set(q)]
    for a in ARCHS:
        S = [data[a][r] for r in SEED_RUNS]
        for dom, skey, ykey in (("nih", "St", "Yt"), ("vindr", "Sg", "Yg_majority")):
            done = {}
            def cover(members, j):
                if (members, j) not in done:
                    sc = np.mean([S[m]["Sc"][:, j] for m in members], axis=0)
                    se = np.mean([S[m][skey][:, j] for m in members], axis=0)
                    t = threshold(sc[S[0]["Yc"][:, j] == 1])
                    done[members, j] = float((se[S[0][ykey][:, j] == 1] >= t).mean())
                return done[members, j]
            single = [abs(cover((x,), j) - cover((y,), j)) for x, y in duos for j in range(9)]
            pair = [abs(cover(p, j) - cover(q, j)) for p, q in partitions for j in range(9)]
            ens.append(dict(arch=a, domain=dom, mean_abs_diff_single=np.mean(single), mean_abs_diff_ensemble2=np.mean(pair),
                            ratio=np.mean(pair) / np.mean(single), n_single_pairs=len(duos), n_ensemble_pairings=len(partitions)))
    write("ensemble_exploratory.csv", ens)

    macro = [dict(arch=a, run=r, domain=dom,
                  macro_auroc=np.mean([P[a, r, dom, ld, n]["auroc"] for n in FINDINGS]))
             for a in ARCHS for r in RUNS for dom, ld in (("nih", "nih"), ("vindr", "majority"))]
    write("macro_auroc.csv", macro)
    json.dump(dict(nih_bootstrap_unit=level, B=B, B_auroc=B_AUC, draws=DRAWS, overview=overview, ensemble=ens),
              open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
