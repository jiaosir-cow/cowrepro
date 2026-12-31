"""Training, calibration and evaluation pipelines for Cowmata tail IMU models."""
import argparse, csv, json, statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import STATES, crop_resample, features32, transition_features

RF_CFG = {"n_estimators": 96, "max_depth": 14, "min_samples_leaf": 3,
          "max_features": "sqrt", "class_weight": "balanced_subsample", "n_jobs": 1}
SEEDS = (701, 702, 703, 704, 705)
CLASSES = np.arange(4)


def _save_csv(path, cols, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([cols, *rows])


def load_cowtail(data_dir):
    """Load (N, 3, 256) acceleration windows and metadata from a CowTail directory."""
    d = Path(data_dir)
    with (d / "windows.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    spans = defaultdict(list)
    for i, r in enumerate(rows):
        s0, s1 = int(r["start_index"]), int(r["stop_index"])
        if int(r.get("package_row_index", r.get("row_index", i))) != i or s1 - s0 != 256:
            raise ValueError(f"Window contract violated at row {i}")
        spans[r.get("device_mac", ""), r["session_id"], r.get("segment_id", "")].append((s0, s1))
    for seg in spans.values():
        seg.sort()
        if any(a[1] > b[0] for a, b in zip(seg, seg[1:])):
            raise ValueError("Overlapping windows detected within segment")
    col = lambda k, fn=str: np.array([fn(r[k]) for r in rows])
    X = np.load(d / "acceleration.npy", allow_pickle=False, mmap_mode="r")
    return X, col("display_cow"), col("session_id"), col("event_id"), col("target4", int)


def make_splits(cows, sessions, events, labels, paired_cows=("cowA", "cowB"),
                test_frac=0.2, swap_frac=0.2, seeds=SEEDS):
    """Build chronological unseen-cow, same-day calibrated and random 80:20 splits."""
    splits = {}
    for cow in paired_cows:
        own = np.flatnonzero(cows == cow)
        ordered = sorted(set(sessions[own]), key=lambda s: datetime.strptime(s, "%Y-%m-%d %H_%M_%S"))
        cands = [(abs(m.mean() - test_frac), -cut, own[~m], own[m])
                 for cut in range(1, len(ordered)) for m in (np.isin(sessions[own], ordered[cut:]),)
                 if np.unique(labels[own[~m]]).size == np.unique(labels[own[m]]).size == 4]
        _, _, earlier, test = min(cands, key=lambda c: c[:2])
        unseen = np.flatnonzero(cows != cow)
        if set(events[test]) & (set(events[earlier]) | set(events[unseen])):
            raise ValueError(f"Interval leakage detected for {cow}")
        swap = {c: min(int(np.count_nonzero(labels[unseen] == c) * swap_frac),
                       int(np.count_nonzero(labels[earlier] == c))) for c in CLASSES}
        splits[f"{cow}_test"], splits[f"{cow}_earlier_candidate"], splits[f"{cow}_unseen_train"] = test, earlier, unseen
        for seed in seeds:
            rng = np.random.default_rng(seed)
            pairs = [(rng.choice(unseen[labels[unseen] == c], swap[c], replace=False),
                      rng.choice(earlier[labels[earlier] == c], swap[c], replace=False)) for c in CLASSES]
            rem, cal = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])
            splits[f"{cow}_known_train_{seed}"] = np.sort(np.r_[np.setdiff1d(unseen, rem), cal])
            splits[f"{cow}_same_cow_train_{seed}"] = np.sort(cal)
    for seed in seeds:
        tr, te = next(ShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed).split(labels))
        splits[f"pooled_train_{seed}"], splits[f"pooled_test_{seed}"] = np.sort(tr), np.sort(te)
    return splits


def duration_errors(sessions, labels, splits, preds, seeds=SEEDS, window_s=5.12):
    """Session-level feeding-time bias, absolute error sum and pooling cancellation."""
    per_sess, per_cow = {}, {}
    for cow in ("cowA", "cowB"):
        if f"{cow}_test" not in splits:
            continue
        te = splits[f"{cow}_test"]
        sids = sorted(set(sessions[te]), key=lambda s: datetime.strptime(s, "%Y-%m-%d %H_%M_%S"))
        per_sess[cow], per_cow[cow] = {}, {}
        for arm in ("unseen_cow", "known_cow"):
            signed = {sid: [(int(np.count_nonzero(preds[f"{cow}_{arm}_{s}"][sessions[te] == sid] == 3))
                             - int(np.count_nonzero(labels[te][sessions[te] == sid] == 3))) * window_s for s in seeds]
                      for sid in sids}
            per_sess[cow][arm] = {sid: {"signed_s_mean": statistics.mean(v), "signed_s_min": min(v),
                                        "signed_s_max": max(v), "abs_s_mean": statistics.mean(map(abs, v))}
                                  for sid, v in signed.items()}
            s_abs = [sum(abs(signed[s][i]) for s in sids) for i in range(len(seeds))]
            net = [sum(signed[s][i] for s in sids) for i in range(len(seeds))]
            a_net = [abs(x) for x in net]
            per_cow[cow][arm] = {
                "sum_session_abs_s_mean": statistics.mean(s_abs), "abs_net_signed_s_mean": statistics.mean(a_net),
                "cancellation_s_mean": statistics.mean(s_abs) - statistics.mean(a_net),
                "net_signed_s_min": min(net), "net_signed_s_max": max(net),
            }
    return {"per_session_summary": per_sess, "per_cow_summary": per_cow}


def calibrate_rf(data_dir, out_dir=None, seeds=SEEDS, paired_cows=("cowA", "cowB")):
    """Fit 96-tree Random Forest across random, unseen-cow and calibrated regimes."""
    raw, cows, sessions, events, labels = load_cowtail(data_dir)
    splits = make_splits(cows, sessions, events, labels, paired_cows=paired_cows, seeds=seeds)
    X = features32(raw)
    m_rows, c_rows, preds, f1_map = [], [], {}, {}

    def record(cow_key, seed, arm, tr, te, yp):
        p, r, f1, cnt = precision_recall_fscore_support(labels[te], yp, labels=CLASSES, average=None, zero_division=0)
        ok = cnt > 0
        f1_map[cow_key, seed, arm] = mf1 = float(f1[ok].mean())
        m_rows.append((cow_key, seed, arm, mf1, float(accuracy_score(labels[te], yp)),
                       len(te), len(set(events[te])), len(tr), int(ok.sum())))
        for i, c in enumerate(CLASSES):
            c_rows.append((cow_key, seed, arm, STATES[c], int(cnt[i]), len(set(events[te[labels[te] == c]])),
                           int(np.count_nonzero(labels[tr] == c)),
                           float(p[i]) if ok[i] else "", float(r[i]) if ok[i] else "", float(f1[i]) if ok[i] else ""))

    for seed in seeds:
        fit = lambda tr, te: RandomForestClassifier(random_state=seed, **RF_CFG).fit(X[tr], labels[tr]).predict(X[te])
        for cow in paired_cows:
            te = splits[f"{cow}_test"]
            for arm, key in (("unseen_cow", f"{cow}_unseen_train"), ("known_cow", f"{cow}_known_train_{seed}")):
                preds[f"{cow}_{arm}_{seed}"] = yp = fit(splits[key], te)
                record(cow, seed, arm, splits[key], te, yp)
        ptr, pte = splits[f"pooled_train_{seed}"], splits[f"pooled_test_{seed}"]
        preds[f"pooled_random_{seed}"] = pyp = fit(ptr, pte)
        record("pooled", seed, "pooled_random", ptr, pte, pyp)
        for cow in sorted(set(cows)):
            record(cow, seed, "pooled_random", ptr, pte[cows[pte] == cow], pyp[cows[pte] == cow])

    d_cols = ("cow", "seed", "unseen_cow_macro_f1", "known_cow_macro_f1", "delta_macro_f1")
    deltas = [(cow, seed, f1_map[cow, seed, "unseen_cow"], f1_map[cow, seed, "known_cow"],
               f1_map[cow, seed, "known_cow"] - f1_map[cow, seed, "unseen_cow"])
              for cow in paired_cows for seed in seeds]
    dur = duration_errors(sessions, labels, splits, preds, seeds=seeds)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "split_indices.npz", **splits)
        np.savez_compressed(out / "predictions.npz", **preds)
        _save_csv(out / "metrics_seed.csv",
                  ("cow", "seed", "arm", "macro_f1", "accuracy", "test_windows",
                   "test_intervals", "train_windows", "classes_with_truth"), m_rows)
        _save_csv(out / "metrics_class.csv",
                  ("cow", "seed", "arm", "behaviour", "test_window_support", "test_interval_support",
                   "train_window_support", "precision", "recall", "f1"), c_rows)
        _save_csv(out / "paired_deltas.csv", d_cols, deltas)
        (out / "duration.json").write_text(json.dumps(dur, indent=2) + "\n", encoding="utf-8")
    return {"paired_deltas": [dict(zip(d_cols, r)) for r in deltas], "duration": dur["per_cow_summary"]}


def sweep_rate_window(data_dir, out_csv=None, samples_list=(50, 100, 150, 200, 256),
                      rates=(5, 10, 25, 50), seeds=SEEDS, paired_cows=("cowA", "cowB")):
    """Evaluate window length x anti-aliased sampling rate on held-out cows."""
    raw, cows, sessions, events, labels = load_cowtail(data_dir)
    splits = make_splits(cows, sessions, events, labels, paired_cows=paired_cows, seeds=seeds)
    windows = np.asarray(raw)
    grid = [(256, 50)] + [(n, r) for n in samples_list for r in rates if (n, r) != (256, 50)]
    rows = []
    for n, rate in grid:
        X = features32(crop_resample(windows, samples=n, rate_hz=rate))
        for cow in paired_cows:
            tr, te = splits[f"{cow}_unseen_train"], splits[f"{cow}_test"]
            for seed in seeds:
                yp = RandomForestClassifier(random_state=seed, **RF_CFG).fit(X[tr], labels[tr]).predict(X[te])
                rows.append((cow, seed, n / 50.0, rate, len(te),
                             float(f1_score(labels[te], yp, labels=[0, 1, 2, 3], average="macro"))))
    cols = ("cow", "seed", "duration_s", "rate_hz", "test_windows", "macro_f1")
    if out_csv:
        _save_csv(out_csv, cols, rows)
    return {"rows": len(rows), "baseline_50hz": [dict(zip(cols, r)) for r in rows if r[2] == 5.12 and r[3] == 50]}


def fit_hierarchy(X_train, y_train, X_eval=None, y_eval=None, weights=None,
                  steps=1000, batch_size=32, lr=1e-3, seed=20260909, device="cpu"):
    """Train 828-parameter HierarchicalCCNN from scratch or collar weights."""
    import torch
    from .models import HierarchicalCCNN, load_collar_encoder, masked_losses

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HierarchicalCCNN()
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True) if isinstance(weights, (str, Path)) else weights
        load_collar_encoder(model, state)
    dev = torch.device(device)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.int64)
    for _ in range(steps):
        idx = rng.choice(len(X_tr), size=min(batch_size, len(X_tr)), replace=len(X_tr) < batch_size)
        xb = torch.from_numpy(X_tr[idx]).to(dev)
        yb = torch.from_numpy(y_tr[idx]).to(dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = masked_losses(model(xb), yb)["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.project_constraints()
    res = {"parameters": sum(p.numel() for p in model.parameters()), "steps": steps}
    if X_eval is not None:
        model.eval()
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(X_eval), 256):
                xb = torch.from_numpy(np.asarray(X_eval[i:i + 256], dtype=np.float32)).to(dev)
                chunks.append(model.compose_probabilities(model(xb))["state"].cpu().numpy())
        probs = np.concatenate(chunks, axis=0)
        res["probabilities"] = probs
        if y_eval is not None:
            yp = probs.argmax(axis=1)
            yt = np.asarray(y_eval, dtype=np.int64)
            present = np.unique(yt)
            res["macro_f1"] = float(f1_score(yt, yp, labels=present, average="macro"))
            res["accuracy"] = float(accuracy_score(yt, yp))
    return model, res


def eval_walking(X, y, cows, weights, walking_idx=2, device="cpu"):
    """Zero-target-label walking AP and fixed-threshold precision per cow."""
    import torch
    from .models import Kernel8CCNN

    state = torch.load(weights, map_location="cpu", weights_only=True) if isinstance(weights, (str, Path)) else weights
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    n_cls = state["classifier.2.weight"].shape[0]
    model = Kernel8CCNN(in_channels=3, n_classes=n_cls)
    model.load_state_dict(state, strict=True)
    dev = torch.device(device)
    model.to(dev).eval()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(np.asarray(X[i:i + 256], dtype=np.float32)).to(dev)
            chunks.append(torch.softmax(model(xb), dim=1)[:, -1 if n_cls == 2 else walking_idx].cpu().numpy())
    scores = np.concatenate(chunks)
    out = {}
    for cow in sorted(set(cows)):
        m = cows == cow
        yt = (np.asarray(y)[m] == walking_idx).astype(int)
        yp = (scores[m] >= 0.5).astype(int)
        tp = int(((yp == 1) & (yt == 1)).sum())
        pr = tp / int(yp.sum()) if int(yp.sum()) else 0.0
        out[str(cow)] = {"windows": int(m.sum()), "walking": int(yt.sum()),
                         "ap": float(average_precision_score(yt, scores[m])), "precision": float(pr)}
    return out


def train_transition(X, y, cow_ids, model_kind="logreg", seed=0, n_jobs=4):
    """Leave-one-cow-out equal-cow evaluation for rising vs lying-down views."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    cows = np.asarray(cow_ids)
    feats = transition_features(X) if model_kind == "logreg" else None
    per_cow = {}
    for cow in sorted(set(cows)):
        te = np.flatnonzero(cows == cow)
        tr = np.flatnonzero(cows != cow)
        if set(y[tr]) != {0, 1} or set(y[te]) != {0, 1}:
            continue
        if model_kind == "logreg":
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed))
            clf.fit(feats[tr], y[tr])
            yp = clf.predict(feats[te])
        elif model_kind == "minirocket":
            from aeon.classification.convolution_based import MiniRocketClassifier
            mu = X[tr].mean(axis=(0, 2), keepdims=True)
            sd = np.maximum(X[tr].std(axis=(0, 2), keepdims=True), 1e-6)
            clf = MiniRocketClassifier(n_kernels=10000, n_jobs=n_jobs, random_state=seed)
            clf.fit((X[tr] - mu) / sd, y[tr])
            yp = clf.predict((X[te] - mu) / sd)
        else:
            raise ValueError(f"Unknown transition model: {model_kind}")
        per_cow[str(cow)] = float(f1_score(y[te], yp, labels=[0, 1], average="macro"))
    return {"model": model_kind, "cows_evaluated": len(per_cow),
            "macro_f1": float(statistics.mean(per_cow.values())) if per_cow else 0.0, "per_cow": per_cow}


class CowRepro:
    """Unified high-level interface for Cowmata tail IMU models."""
    def __init__(self, task="rf", weights=None, seed=701, device="cpu"):
        self.task, self.weights, self.seed, self.device = task, weights, seed, device
        self.model = None

    def fit(self, X, y, **kw):
        if self.task == "rf":
            self.model = RandomForestClassifier(random_state=self.seed, **RF_CFG).fit(features32(X), y)
        elif self.task == "hierarchy":
            self.model, _ = fit_hierarchy(X, y, weights=self.weights, seed=self.seed, device=self.device, **kw)
        elif self.task == "logreg":
            self.model = make_pipeline(
                StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, random_state=self.seed)
            ).fit(transition_features(X), y)
        else:
            raise ValueError(f"Unsupported task for .fit(): {self.task}")
        return self

    def predict_proba(self, X):
        if self.task == "rf":
            return self.model.predict_proba(features32(X))
        if self.task == "logreg":
            return self.model.predict_proba(transition_features(X))
        if self.task == "hierarchy":
            import torch
            self.model.eval()
            xb = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
            with torch.inference_mode():
                return self.model.compose_probabilities(self.model(xb))["state"].cpu().numpy()
        raise ValueError(f"Unsupported task: {self.task}")

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def train(self, data_dir, out_dir=None, **kw):
        if self.task == "rf":
            return calibrate_rf(data_dir, out_dir=out_dir, **kw)
        if self.task == "sweep":
            return sweep_rate_window(data_dir, out_csv=out_dir, **kw)
        raise ValueError(f"Use fit() or CLI subcommand for task={self.task}")


def _cli_transfer(a):
    X, cows, _, events, y = load_cowtail(a.data)
    tr_all = np.flatnonzero(cows != a.test_cow)
    te = np.flatnonzero(cows == a.test_cow)
    rng = np.random.default_rng(a.seed)
    ev_pool = sorted(set(events[tr_all]))
    keep = set(rng.choice(ev_pool, size=max(1, round(len(ev_pool) * a.budget)), replace=False))
    tr = tr_all[np.isin(events[tr_all], list(keep))]
    _, res = fit_hierarchy(np.asarray(X[tr]), y[tr], X_eval=np.asarray(X[te]), y_eval=y[te],
                           weights=a.weights, steps=a.steps, seed=a.seed, device=a.device)
    res.pop("probabilities", None)
    res.update(test_cow=a.test_cow, budget=a.budget, train_windows=int(len(tr)), test_windows=int(len(te)))
    return res


def _cli_transition(a):
    d = Path(a.data)
    X = np.load(d / "X.npy", allow_pickle=False)
    y = np.load(d / "y.npy", allow_pickle=False)
    with (d / "windows.csv").open(encoding="utf-8-sig", newline="") as f:
        cows = [r["cow_id"] for r in csv.DictReader(f)]
    return train_transition(X, y, cows, model_kind=a.model, seed=a.seed, n_jobs=a.n_jobs)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cowrepro", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Chronological unseen-cow vs same-day calibrated RF")
    p_cal.add_argument("--data", required=True)
    p_cal.add_argument("--out", default=None)

    p_sw = sub.add_parser("sweep", help="Window duration x anti-aliased sampling-rate sweep")
    p_sw.add_argument("--data", required=True)
    p_sw.add_argument("--out", default=None)

    p_tr = sub.add_parser("transfer", help="828-param HierarchicalCCNN transfer or scratch training")
    p_tr.add_argument("--data", required=True)
    p_tr.add_argument("--test-cow", default="cowA")
    p_tr.add_argument("--budget", type=float, default=0.10)
    p_tr.add_argument("--weights", default=None)
    p_tr.add_argument("--steps", type=int, default=1000)
    p_tr.add_argument("--seed", type=int, default=20260909)
    p_tr.add_argument("--device", default="cpu")

    p_wk = sub.add_parser("walking", help="Zero-shot collar-to-tail walking AP and precision")
    p_wk.add_argument("--data", required=True)
    p_wk.add_argument("--weights", required=True)
    p_wk.add_argument("--device", default="cpu")

    p_ts = sub.add_parser("transition", help="Leave-one-cow-out posture-transition direction")
    p_ts.add_argument("--data", required=True)
    p_ts.add_argument("--model", choices=("logreg", "minirocket"), default="logreg")
    p_ts.add_argument("--seed", type=int, default=0)
    p_ts.add_argument("--n-jobs", type=int, default=4)

    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        out = calibrate_rf(a.data, out_dir=a.out)
    elif a.cmd == "sweep":
        out = sweep_rate_window(a.data, out_csv=a.out)
    elif a.cmd == "transfer":
        out = _cli_transfer(a)
    elif a.cmd == "walking":
        X, cows, _, _, y = load_cowtail(a.data)
        out = eval_walking(X, y, cows, a.weights, device=a.device)
    else:
        out = _cli_transition(a)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
