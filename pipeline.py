

import os, sys, time, json, math, gc, glob, queue, threading, traceback, platform, shutil
import warnings; warnings.filterwarnings("ignore")
import numpy as np

FAST = os.environ.get("FULL_FAST") == "1"        # tiny config, only for plumbing tests
INPUT_ROOT = os.environ.get("FULL_INPUT", "/kaggle/input")
WORK = os.environ.get("FULL_WORK", "/kaggle/working/results")
def _pick_tmp():
    if os.environ.get("FULL_TMP"): return os.environ["FULL_TMP"]
    for d in ("/kaggle/temp", "/tmp", "/kaggle/working/tmp"):
        try:
            os.makedirs(d, exist_ok=True)
            if shutil.disk_usage(d).free > 10e9: return d
        except Exception: pass
    return "/kaggle/working/tmp"
TMP = _pick_tmp()
CFG = dict(
    IMG=256, CROP=224, SEED=0, SPLIT_SEED=1,  # SEED=0 fixes WHICH 60k NIH images are used; SPLIT_SEED fixes the patient split
    SEEDS=[int(x) for x in os.environ.get("CXR_SEEDS", "1,2,3").split(",")],   # each seed = new training run on the same patient split
    BOOT=20 if FAST else 400,
    NIH_MAX=400 if FAST else 60000,          # NIH images used (patient-wise sample); raise to 112120 later
    EPOCHS=1 if FAST else 6, BATCH=16 if FAST else 64,
    MODELS=[("densenet121", 2e-4), ("convnext_tiny", 1e-4)],
    MAX_TRAIN_MIN=100,                        # per model
    TIME_LIMIT_H=10.0,                        # do not start new heavy stages after this
    ALPHAS=[0.05, 0.10, 0.20], MAIN_ALPHA=0.10,
    REPS=5 if FAST else 100, N_LIST=[20, 50] if FAST else [50, 100, 200, 500, 1000, 2000],
)
for d in (WORK, TMP): os.makedirs(d, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f"[{(time.time()-T0)/60:6.1f} min]", *a, flush=True)

import faulthandler
def mem_gb():
    try:
        import psutil; return psutil.Process().memory_info().rss / 1e9, psutil.virtual_memory().available / 1e9
    except Exception:
        return float("nan"), float("nan")
def arm_watchdog(minutes=8):
    """if no progress for `minutes`, print every thread's stack trace (so a silent hang becomes visible in the log)"""
    try: faulthandler.dump_traceback_later(minutes * 60, repeat=False, file=sys.__stdout__)
    except Exception:
        try: faulthandler.dump_traceback_later(minutes * 60, repeat=False)
        except Exception: pass

# (NIH pattern, VinBigData class name, short name)
LABELS = [("Atelectasis", "Atelectasis", "Atelectasis"), ("Cardiomegaly", "Cardiomegaly", "Cardiomegaly"),
          ("Consolidation", "Consolidation", "Consolidation"), ("Effusion", "Pleural effusion", "Effusion"),
          ("Infiltration", "Infiltration", "Infiltration"), ("Nodule|Mass", "Nodule/Mass", "Nodule/Mass"),
          ("Pleural_Thickening", "Pleural thickening", "Pleural thick."), ("Pneumothorax", "Pneumothorax", "Pneumothorax"),
          ("Fibrosis", "Pulmonary fibrosis", "Fibrosis")]
L = len(LABELS); SHORT = [x[2] for x in LABELS]

# ------------------------------------------------------------ 0. preflight
def walk_find(pred_dir=None, fname=None, maxdepth=5, prune_images=True):
    res = []
    for root, dirs, files in os.walk(INPUT_ROOT):
        depth = root[len(INPUT_ROOT):].count(os.sep)
        if pred_dir and pred_dir(os.path.basename(root).lower()): res.append(root)
        if fname:
            for f in files:
                if f.lower() == fname.lower(): res.append(os.path.join(root, f))
        if depth >= 1: dirs[:] = [d for d in dirs if d.lower() not in ("images", "train", "test")]
        if depth >= maxdepth: dirs[:] = []
    return res

def preflight():
    log("PREFLIGHT: looking for the three inputs under", INPUT_ROOT)
    for root, dirs, files in os.walk(INPUT_ROOT):          # show the top of the input tree
        depth = root[len(INPUT_ROOT):].count(os.sep)
        if depth <= 2: print("   " * depth + (os.path.basename(root) or INPUT_ROOT), f"[{len(dirs)} dirs, {len(files)} files]")
        if depth >= 2: dirs[:] = []
    found, problems = {}, []
    # labels of the target
    cands = [c for c in walk_find(fname="train.csv", prune_images=True) if "vinbigdata-chest-xray-abnormalities" in c.lower()]
    if cands: found["vin_csv"] = cands[0]
    else: problems.append("competition 'VinBigData Chest X-ray Abnormalities Detection' (its train.csv) is not attached")
    # target images
    dirs_ = walk_find(pred_dir=lambda n: "vinbigdata-chest-xray-resized-png-256x256" in n, maxdepth=4, prune_images=False)
    if dirs_: found["vin_img"] = dirs_[0]
    else: problems.append("dataset 'VinBigData Chest X-ray Resized PNG (256x256)' by xhlulu is not attached")
    # source
    nih = walk_find(fname="Data_Entry_2017.csv", maxdepth=5)
    if nih: found["nih_csv"] = nih[0]
    else: problems.append("dataset 'NIH Chest X-rays' (Data_Entry_2017.csv) is not attached")
    log("found:", json.dumps(found, indent=1))
    if problems:
        msg = "STOPPING EARLY - missing inputs:\n  - " + "\n  - ".join(problems) + \
              "\nFix: right panel -> Input -> + Add Input -> use the Datasets / Competitions filter (NOT Notebooks)."
        print(msg, flush=True); raise SystemExit(msg)
    return found

# ------------------------------------------------------------- 1. data prep
_MM = {}
def _init_worker(path, n, size):
    _MM["a"] = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, size, size))
def _load_one(args):
    i, p, size = args
    from PIL import Image
    try:
        im = Image.open(p)
        if im.mode.startswith("I") or im.mode == "F":           # 16/32-bit -> scale to 8-bit
            a = np.asarray(im).astype(np.float32); lo, hi = a.min(), a.max()
            im = Image.fromarray(((a - lo) / max(hi - lo, 1) * 255).astype(np.uint8))
        else: im = im.convert("L")
        if im.size != (size, size): im = im.resize((size, size), Image.BILINEAR)
        _MM["a"][i] = np.asarray(im, dtype=np.uint8); return 0
    except Exception as e:
        _MM["a"][i] = 0; return 1

def build_array(paths, out_path, size):
    n = len(paths)
    a = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=(n, size, size)); a.flush(); del a
    from multiprocessing import Pool
    bad = 0; t = time.time()
    with Pool(min(4, os.cpu_count() or 1), initializer=_init_worker, initargs=(out_path, n, size)) as pool:
        for k, r in enumerate(pool.imap_unordered(_load_one, [(i, p, size) for i, p in enumerate(paths)], chunksize=32)):
            bad += r
            if (k + 1) % 5000 == 0: log(f"   loaded {k+1}/{n} images ({(k+1)/(time.time()-t):.0f} img/s)")
    log(f"   array done: {n} images, {bad} unreadable, {time.time()-t:.0f}s")
    return np.array(np.memmap(out_path, dtype=np.uint8, mode="r", shape=(n, size, size)))

def prep_nih(csv):
    import pandas as pd
    rng = np.random.default_rng(CFG["SEED"])
    df = pd.read_csv(csv)
    pats = df["Patient ID"].unique(); rng.shuffle(pats)
    per = df.groupby("Patient ID").size()
    keep, tot = [], 0
    for p in pats:
        keep.append(p); tot += per[p]
        if tot >= CFG["NIH_MAX"]: break
    df = df[df["Patient ID"].isin(set(keep))].reset_index(drop=True)
    # patient-wise split 70/10/10/10
    kp = np.array(keep)
    pid = df["Patient ID"].values
    Y = np.stack([df["Finding Labels"].str.contains(pat, regex=True).values for pat, _, _ in LABELS], 1).astype(np.uint8)
    base = os.path.dirname(csv); index = {}
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith(".png"): index[f] = os.path.join(root, f)
    ok = df["Image Index"].isin(index).values
    log(f"NIH: {len(df)} images selected, {int(ok.sum())} found on disk, patients {len(kp)}")
    df, Y, pid = df[ok].reset_index(drop=True), Y[ok], pid[ok]
    X = build_array([index[f] for f in df["Image Index"]], os.path.join(TMP, "nih_256.u8"), CFG["IMG"])
    return X, Y, pid

def make_split(pid, seed):
    """patient-wise 70/10/10/10 split, different for every seed"""
    pats = np.unique(pid); rng = np.random.default_rng(1000 + seed); rng.shuffle(pats); nk = len(pats)
    grp = {}
    for name, ps in zip(["train", "val", "cal", "test"], np.split(pats, [int(nk * .7), int(nk * .8), int(nk * .9)])): grp.update({p: name for p in ps})
    return np.array([grp[p] for p in pid])

def prep_vin(csv, imgdir):
    import pandas as pd
    ann = pd.read_csv(csv)
    ids = np.array(sorted(ann.image_id.unique()))
    index = {}
    for root, _, files in os.walk(imgdir):
        for f in files:
            if f.lower().endswith(".png"): index[f[:-4]] = os.path.join(root, f)
    keep = np.array([i in index for i in ids]); ids = ids[keep]
    if FAST: ids = ids[:300]
    log(f"VinBigData: {len(ids)} labelled images with a PNG ({len(index)} PNGs in folder)")
    nr = ann.groupby("image_id").rad_id.nunique().reindex(ids).values
    pos = ann[ann.class_name != "No finding"].groupby(["image_id", "class_name"]).rad_id.nunique().unstack(fill_value=0)
    cnt = pos.reindex(ids, fill_value=0).reindex(columns=[v for _, v, _ in LABELS], fill_value=0).values
    Y = {"any": (cnt >= 1), "majority": (cnt * 2 > nr[:, None]), "unanimous": ((cnt == nr[:, None]) & (nr[:, None] >= 2))}
    Y = {k: v.astype(np.uint8) for k, v in Y.items()}
    rd = ann.groupby("image_id").rad_id.unique()
    pos_sets = ann[ann.class_name != "No finding"].groupby(["image_id", "rad_id"]).class_name.apply(set).to_dict()
    rr = np.random.default_rng(5); single = np.zeros((len(ids), L), np.uint8)
    for i, iid in enumerate(ids):                     # label as seen by ONE randomly chosen reader of the three
        r = rd[iid][rr.integers(len(rd[iid]))]; cs = pos_sets.get((iid, r), set())
        for j, (_, v, _) in enumerate(LABELS): single[i, j] = v in cs
    Y["single"] = single
    log("   readers per image:", dict(zip(*np.unique(nr, return_counts=True))))
    X = build_array([index[i] for i in ids], os.path.join(TMP, "vin_256.u8"), CFG["IMG"])
    return X, Y, ids, nr

# --------------------------------------------------------------- 2. training
import torch, torch.nn as nn
def make_loader(X, Y, bs, train, rng):
    """background thread yielding (uint8 batch tensor, labels) so CPU indexing overlaps GPU work"""
    n = len(X); order = rng.permutation(n) if train else np.arange(n)
    q = queue.Queue(maxsize=6)
    def work():
        try:
            for s in range(0, n, bs):
                idx = np.sort(order[s:s + bs])
                if train and len(idx) < bs // 2: break
                xb = torch.from_numpy(X[idx]); yb = None if Y is None else torch.from_numpy(Y[idx].astype(np.float32))
                q.put((xb, yb))
            q.put(None)
        except Exception as e:
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while True:
        try: item = q.get(timeout=600)
        except queue.Empty: raise RuntimeError('data loader thread produced nothing for 10 min (hang)')
        if item is None: return
        if isinstance(item, Exception): raise item
        yield item

def to_input(xb, train):
    C, S = CFG["CROP"], CFG["IMG"]
    x = xb.cuda(non_blocking=True).float().div_(255.0)               # B,S,S
    if train:
        B = x.shape[0]; out = torch.empty(B, C, C, device=x.device)
        ox = torch.randint(0, S - C + 1, (B,)).tolist(); oy = torch.randint(0, S - C + 1, (B,)).tolist()
        fl = (torch.rand(B) < 0.5).tolist()
        for b in range(B):
            c = x[b, oy[b]:oy[b] + C, ox[b]:ox[b] + C]; out[b] = c.flip(-1) if fl[b] else c
        a = (1 + 0.2 * (torch.rand(B, 1, 1, device=x.device) - .5) * 2); bb = 0.1 * (torch.rand(B, 1, 1, device=x.device) - .5) * 2
        x = (out * a + bb).clamp_(0, 1)
    else:
        o = (S - C) // 2; x = x[:, o:o + C, o:o + C]
    return ((x - 0.45) / 0.225).unsqueeze(1)

class Net(nn.Module):
    def __init__(self, arch, n_out):
        super().__init__()
        import timm
        try: self.m = timm.create_model(arch, pretrained=True, num_classes=n_out, in_chans=1)
        except Exception as e:
            log("WARNING: could not load pretrained weights for", arch, "->", repr(e)[:120], "-> random init")
            self.m = timm.create_model(arch, pretrained=False, num_classes=n_out, in_chans=1)
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            f = self.m.forward_features(x)
            p = self.m.forward_head(f, pre_logits=True); lo = self.m.forward_head(f)
        return lo.float(), p.float()

@torch.no_grad()
def predict(model, X, bs=128):
    model.eval(); P, F = [], []
    for xb, _ in make_loader(X, None, bs, False, None):
        lo, f = model(to_input(xb, False)); P.append(torch.sigmoid(lo).cpu().numpy()); F.append(f.cpu().numpy())
    return np.concatenate(P), np.concatenate(F)

def macro_auc(Y, S):
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(Y[:, j], S[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
    return float(np.mean(a)) if a else float("nan")

def train_model(arch, lr, seed, Xtr, Ytr, Xva, Yva):
    ck = os.path.join(TMP, f"{arch}_s{seed}.pt"); ngpu = torch.cuda.device_count()
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(arch, L).cuda(); model = nn.DataParallel(net) if ngpu > 1 else net
    attempt = int(os.environ.get("CXR_ATTEMPT", "1"))
    bs = CFG["BATCH"]; spe = max(1, len(Xtr) // bs); total = CFG["EPOCHS"] * spe
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    scaler = torch.amp.GradScaler("cuda"); rng = np.random.default_rng(seed + 100 * (attempt - 1)); best, step, t0 = -1, 0, time.time()
    log(f"{arch} seed {seed}: training on {len(Xtr)} imgs, {CFG['EPOCHS']} epochs, bs {bs}, {ngpu} GPU(s)")
    for ep in range(CFG["EPOCHS"]):
        model.train(); run, nb, te = 0.0, 0, time.time()
        for xb, yb in make_loader(Xtr, Ytr, bs, True, rng):
            x = to_input(xb, True); y = yb.cuda(non_blocking=True)
            lo, _ = model(x); loss = nn.functional.binary_cross_entropy_with_logits(lo, y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); nb += 1; step += 1
            if nb % 100 == 0:
                arm_watchdog(); r_, a_ = mem_gb()
                log(f"   {arch} ep{ep+1} step {nb}/{spe} loss {run/nb:.4f} ({nb*bs/(time.time()-te):.0f} img/s) | RAM used {r_:.1f} GB, free {a_:.1f} GB")
            if (time.time() - t0) / 60 > CFG["MAX_TRAIN_MIN"]: break
        Sv, _ = predict(model, Xva); auc = macro_auc(Yva, Sv)
        log(f"{arch}: epoch {ep+1}/{CFG['EPOCHS']}  train loss {run/max(nb,1):.4f}  val macro-AUROC {auc:.4f}  ({(time.time()-te)/60:.1f} min)")
        if auc > best or best < 0: best = auc; torch.save(net.state_dict(), ck)
        if (time.time() - t0) / 60 > CFG["MAX_TRAIN_MIN"]: log(f"{arch}: time budget reached, stopping"); break
    net.load_state_dict(torch.load(ck)); log(f"{arch}: best val macro-AUROC {best:.4f}")
    return model

def domain_probs(F_src, F_tgt):
    """P(external) for every calibration image (cross-fitted) and for every external image"""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1); m = min(len(F_tgt), 8000)
    used = rng.choice(len(F_tgt), m, replace=False); rest = np.setdiff1d(np.arange(len(F_tgt)), used)
    X = np.vstack([F_src, F_tgt[used]]); y = np.r_[np.zeros(len(F_src)), np.ones(m)]
    scaler = StandardScaler(); X = scaler.fit_transform(X)
    pca = PCA(n_components=min(64, X.shape[1], len(X) - 1), random_state=0); X = pca.fit_transform(X)
    Xr = pca.transform(scaler.transform(F_tgt[rest])) if len(rest) else None
    p = np.zeros(len(X)); pr = np.zeros(len(rest))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        clf = LogisticRegression(C=0.05, max_iter=500).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        if Xr is not None: pr += clf.predict_proba(Xr)[:, 1] / 5
    p_tgt = np.zeros(len(F_tgt)); p_tgt[used] = p[len(F_src):]; p_tgt[rest] = pr
    return p[:len(F_src)], p_tgt, float(roc_auc_score(y, p)), m



# ================= everything below is new for the rerun; everything above is the original code =================
import hashlib, random
ROOT = os.environ["PJR_ROOT"]
_HYPER = json.loads(os.environ["PJR_HYPER"])
CFG.update({k: v for k, v in _HYPER.items() if k in ("IMG", "CROP", "EPOCHS", "BATCH", "SPLIT_SEED", "NIH_MAX")})
CFG["MODELS"] = [tuple(m) for m in _HYPER["MODELS"]]
if FAST:                                   # smoke test: tiny amounts of data
    CFG.update(EPOCHS=1, BATCH=16, NIH_MAX=400)
NAMES_NPZ = ("Yc", "Yt")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_labels(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest()


def job_prep():
    found = preflight()
    json.dump(found, open(f"{TMP}/found.json", "w"))
    log("STAGE 1: data preparation")
    Xn, Yn, pid = prep_nih(found["nih_csv"])
    Xv, Yv, ids, nr = prep_vin(found["vin_csv"], found["vin_img"])
    np.save(f"{TMP}/Xn.npy", Xn); np.save(f"{TMP}/Xv.npy", Xv)
    np.savez(f"{TMP}/meta.npz", Yn=Yn, pid=np.asarray(pid), ids=ids.astype(str), nr=nr, **{f"Yg_{k}": v for k, v in Yv.items()})
    log("prepared arrays saved")


def job_integrity():
    """stop before any training if the data or the split are not the intended ones"""
    import pandas as pd
    found = json.load(open(f"{TMP}/found.json"))
    m = np.load(f"{TMP}/meta.npz"); Yn, pid, ids, nr = m["Yn"], m["pid"], m["ids"], m["nr"]
    Xn, Xv = np.load(f"{TMP}/Xn.npy"), np.load(f"{TMP}/Xv.npy")
    split = make_split(pid, CFG["SPLIT_SEED"]); sp = {k: np.where(split == k)[0] for k in ("train", "val", "cal", "test")}
    problems, warnings_ = [], []
    sizes = {k: int(len(v)) for k, v in sp.items()}
    overlap = {f"{a}/{b}": int(len(np.intersect1d(pid[sp[a]], pid[sp[b]]))) for i, a in enumerate(sp) for b in list(sp)[i + 1:]}
    if any(overlap.values()):
        problems.append(f"patients shared between partitions: {overlap}")
    Yg = {k[3:]: m[k] for k in m.files if k.startswith("Yg_")}
    fp = {"Yc": sha_labels(Yn[sp["cal"]]), "Yt": sha_labels(Yn[sp["test"]]), **{"Yg_" + k: sha_labels(v) for k, v in Yg.items()},
          "ids": hashlib.sha256("\n".join(ids.astype(str)).encode()).hexdigest()}
    expected = json.loads(os.environ["PJR_EXPECTED"])
    if not FAST:
        if sizes != {"train": 41469, "val": 6336, "cal": 5920, "test": 6280}:
            problems.append(f"split sizes differ from the original split 1: {sizes}")
        if len(pid) != 60005 or len(np.unique(pid)) != 16553:
            problems.append(f"NIH: {len(pid)} images, {len(np.unique(pid))} patients (expected 60005, 16553)")
        if len(ids) != 15000:
            problems.append(f"VinDr: {len(ids)} images (expected 15000)")
        for k, v in expected.items():
            if fp[k] != v:
                problems.append(f"{k} differs from the earlier runs: the labels, split or image order are not the same")
    if not np.all(nr == 3):
        warnings_.append(f"reader counts per VinDr image: {dict(zip(*np.unique(nr, return_counts=True)))}")
    # image level checks: unreadable (all-zero) and byte-identical images
    out = {}
    for name, X in (("nih", Xn), ("vindr", Xv)):
        blank = int((X.reshape(len(X), -1).max(1) == 0).sum())
        digests = [hashlib.md5(x.tobytes()).hexdigest() for x in X]
        dup = len(digests) - len(set(digests))
        if blank:
            problems.append(f"{name}: {blank} images are completely black (unreadable)")
        if dup:
            warnings_.append(f"{name}: {dup} byte-identical duplicate images after resizing")
        out[name] = dict(n=len(X), shape=list(X.shape[1:]), dtype=str(X.dtype), mean_pixel=round(float(X[:200].mean()), 2), blank=blank, duplicates=dup,
                         sha256_array=hashlib.sha256(X.tobytes()).hexdigest())
        if X.shape[1:] != (CFG["IMG"], CFG["IMG"]):
            problems.append(f"{name}: image size {X.shape[1:]}")
    x = to_input(torch.from_numpy(Xn[:4]), False) if torch.cuda.is_available() else None
    if x is not None:
        out["network_input_sample"] = dict(shape=list(x.shape), min=round(float(x.min()), 3), max=round(float(x.max()), 3))
    out.update(split_sizes=sizes, patient_overlap=overlap, label_counts={k: dict(zip(SHORT, v.sum(0).tolist())) for k, v in
               {"nih_train": Yn[sp["train"]], "nih_cal": Yn[sp["cal"]], "nih_test": Yn[sp["test"]], "vindr_majority": Yg["majority"]}.items()},
               fingerprints=fp, csv_sha256={"nih": sha_file(found["nih_csv"]), "vindr": sha_file(found["vin_csv"])},
               problems=problems, warnings=warnings_)
    json.dump(out, open(f"{ROOT}/reports/integrity_checks.json", "w"), indent=1, default=int)
    # manifest of split 1 (image index and partition) and the patient file used by the analysis
    df = pd.read_csv(found["nih_csv"])
    rng = np.random.default_rng(CFG["SEED"]); pats = df["Patient ID"].unique(); rng.shuffle(pats); per = df.groupby("Patient ID").size()
    keep, tot = [], 0
    for p_ in pats:
        keep.append(p_); tot += per[p_]
        if tot >= CFG["NIH_MAX"]:
            break
    sel = df[df["Patient ID"].isin(set(keep))].reset_index(drop=True)
    if len(sel) == len(pid):
        pd.DataFrame({"image": sel["Image Index"], "partition": split}).to_csv(f"{ROOT}/reports/split1_manifest.csv", index=False)
    if len(sel) == len(pid):                      # characteristics of each partition (reporting checklist)
        demo = {}
        for part in ("train", "val", "cal", "test"):
            g = sel[split == part]
            row = dict(images=int(len(g)), patients=int(g["Patient ID"].nunique()))
            if "Patient Age" in g:
                age = pd.to_numeric(g["Patient Age"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
                age = age[age <= 110]
                row.update(age_median=float(age.median()), age_q1=float(age.quantile(.25)), age_q3=float(age.quantile(.75)))
            for col in ("Patient Gender", "View Position"):
                if col in g:
                    row[col] = {str(k): int(v) for k, v in g[col].value_counts().items()}
            demo[part] = row
        json.dump(demo, open(f"{ROOT}/reports/nih_demographics.json", "w"), indent=1)
    np.savez_compressed(f"{ROOT}/reports/nih_patients.npz", **{f"split1_{k}": pid[sp[k]] for k in ("cal", "test")},
                        **{f"split1_{k}_Y": Yn[sp[k]] for k in ("cal", "test")})
    for w in warnings_:
        log("WARNING:", w)
    log("integrity:", "OK" if not problems else problems)
    if problems:
        raise SystemExit("integrity check failed: " + "; ".join(problems))


def job_weights():
    """put the exact weight revisions of the earlier runs into the local cache; training jobs then load them offline"""
    spec = json.loads(os.environ["PJR_WEIGHTS"]); own = os.environ.get("PJR_WEIGHTS_DIR", "")
    info = {}
    for arch, (repo, commit) in spec.items():
        if FAST and os.environ.get("PJR_LOCAL_TEST") == "1":
            info[arch] = dict(repo=repo, commit=commit, sha256="local-test"); continue
        hub = os.path.join(os.environ["HF_HOME"], "hub", "models--" + repo.replace("/", "--"))
        if own:
            snap = os.path.join(hub, "snapshots", commit); os.makedirs(snap, exist_ok=True)
            shutil.copy(os.path.join(own, arch + ".safetensors"), os.path.join(snap, "model.safetensors"))
        else:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo, "model.safetensors", revision=commit)
            try:
                hf_hub_download(repo, "config.json", revision=commit)
            except Exception:
                pass
        os.makedirs(os.path.join(hub, "refs"), exist_ok=True)
        open(os.path.join(hub, "refs", "main"), "w").write(commit)          # "main" now means the recorded revision
        path = os.path.join(hub, "snapshots", commit, "model.safetensors")
        info[arch] = dict(repo=repo, commit=commit, sha256=sha_file(path))
        log(arch, "weights", commit[:10], "sha256", info[arch]["sha256"][:16])
    if not (FAST and os.environ.get("PJR_LOCAL_TEST") == "1"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        import timm, huggingface_hub
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        for arch in spec:
            timm.create_model(arch, pretrained=True, num_classes=L, in_chans=1)          # fails here rather than during training
    json.dump(info, open(f"{ROOT}/environment/weights.json", "w"), indent=1)


def set_determinism(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if os.environ.get("PJR_DETERMINISTIC") == "1":
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)          # operations without a deterministic version only warn


def job_train(arch, seed, run_id):
    import warnings
    warnings.filterwarnings("default", message=".*deterministic.*")       # record which operations are not deterministic
    lr = dict(CFG["MODELS"])[arch]; arm_watchdog()
    m = np.load(f"{TMP}/meta.npz"); Yn, pid, ids, nr = m["Yn"], m["pid"], m["ids"], m["nr"]
    Yv = {k[3:]: m[k] for k in m.files if k.startswith("Yg_")}
    Xn = np.load(f"{TMP}/Xn.npy"); Xv = np.load(f"{TMP}/Xv.npy")
    split = make_split(pid, CFG["SPLIT_SEED"]); sp = {k: np.where(split == k)[0] for k in ("train", "val", "cal", "test")}
    set_determinism(seed)
    log(f"=== {run_id} | GPUs {torch.cuda.device_count()} | deterministic={os.environ.get('PJR_DETERMINISTIC')} | split sizes",
        {k: len(v) for k, v in sp.items()})
    model = train_model(arch, lr, seed, Xn[sp["train"]], Yn[sp["train"]], Xn[sp["val"]], Yn[sp["val"]])
    Sv, _ = predict(model, Xn[sp["val"]])
    Sc, Fc = predict(model, Xn[sp["cal"]]); St, _ = predict(model, Xn[sp["test"]]); Sg, Fg = predict(model, Xv)
    out = f"{ROOT}/predictions/{run_id}_scores.npz"
    arrays = dict(Sc=Sc, St=St, Sg=Sg, Sv=Sv, Yc=Yn[sp["cal"]], Yt=Yn[sp["test"]], Yv=Yn[sp["val"]], ids=ids, nr=nr, **{f"Yg_{k}": v for k, v in Yv.items()})
    np.savez_compressed(out[:-4] + ".part.npz", **arrays)
    ck = os.path.join(TMP, f"{arch}_s{seed}.pt")
    shutil.copy(ck, f"{ROOT}/checkpoints/{run_id}.pt.tmp"); os.replace(f"{ROOT}/checkpoints/{run_id}.pt.tmp", f"{ROOT}/checkpoints/{run_id}.pt")
    peak = torch.cuda.max_memory_allocated() / 1e9
    del model; gc.collect(); torch.cuda.empty_cache(); arm_watchdog()
    pc, pv, auc, used = domain_probs(Fc, Fg)
    np.savez_compressed(out[:-4] + ".part.npz", **arrays, dom_p_cal=pc, dom_p_vin=pv, dom_auc=auc, dom_n_vin_fit=used)
    os.replace(out[:-4] + ".part.npz", out)                      # the file appears only when it is complete
    log(f"domain classifier AUROC {auc:.3f} | peak GPU memory {peak:.1f} GB")
    log(f"JOB DONE: {run_id}")


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "prep": job_prep()
    elif job == "integrity": job_integrity()
    elif job == "weights": job_weights()
    elif job == "train": job_train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
