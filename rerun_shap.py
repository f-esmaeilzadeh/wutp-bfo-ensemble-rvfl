# -*- coding: utf-8 -*-
"""Regenerate the SHAP analysis from the saved re-run results.

Reads  : RESULTS_rerun/raw_results_local.json
Writes : RESULTS_rerun_shap/  (ranking CSV, per-dataset values, rho summary, report)

The model is rebuilt from the saved sel_idx + Params and retrained, so the
reported Test BA can be checked against the saved one (mismatch => invalid).
"""
import io, json, os, sys, time
import numpy as np
import torch
import shap
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from rerun_local import build_namespace

RAW = os.path.join(ROOT, "RESULTS_rerun", "raw_results_local.json")
OUT = os.path.join(ROOT, "RESULTS_rerun_shap")

# Variant reported in manuscript Table 11
TABLE11 = {
    "Diabetic":         "BFO+WUTP+EnsembleRVFL",
    "ILPD":             "BFO+WUTP+EnsembleRVFL",
    "Dermatology":      "WUTP+EnsembleRVFL",
    "Breast Cancer":    "BFO+WUTP+EnsembleRVFL",
    "Cardiotocography": "BFO+WUTP+EnsembleRVFL",
    "Hepatitis":        "BFO+EnsembleRVFL",
    "Heart":            "BFO+WUTP+EnsembleRVFL",
    "Lymphography":     "WUTP+EnsembleRVFL",
}


def to_2d(sv, n_cls):
    if isinstance(sv, list):
        if n_cls == 2:
            return np.asarray(sv[1])
        return np.mean([np.abs(np.asarray(s)) for s in sv], axis=0)
    arr = np.asarray(sv)
    if arr.ndim == 3:
        if n_cls == 2:
            return arr[:, :, 1]
        return np.mean(np.abs(arr), axis=2)
    return arr


def main():
    os.makedirs(OUT, exist_ok=True)
    ns = build_namespace()
    load_dataset = ns["load_dataset"]
    build_model = ns["build_model"]
    cap_h = ns["_cap_hidden_size"]
    class_weights = ns["_compute_class_weights"]
    DATASETS = ns["DATASETS"]

    with io.open(RAW, encoding="utf-8") as fh:
        all_res = json.load(fh)

    rows, per_ds = [], {}
    for ds in [d for d in TABLE11 if d in DATASETS]:
        method = TABLE11[ds]
        key = "%s__%s__seed42" % (ds, method)
        if key not in all_res or "error" in all_res[key]:
            print("[skip] %s -> %s" % (ds, key))
            continue
        res = all_res[key]
        t0 = time.time()

        data = load_dataset(DATASETS[ds], seed=42)
        sel = np.array(res["sel_idx"], dtype=int)
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(data["x_train"][:, sel]).astype(np.float32)
        Xva = scaler.transform(data["x_val"][:, sel]).astype(np.float32)
        Xte = scaler.transform(data["x_test"][:, sel]).astype(np.float32)

        params = dict(res["Params"])
        params["H"] = cap_h(params["H"], len(sel))
        n_cls = int(data["n_classes"])
        torch.manual_seed(42)
        np.random.seed(42)
        model = build_model("EnsembleRVFL", input_size=len(sel), hidden_size=int(params["H"]),
                            num_classes=n_cls, params=params, seed=42)
        X_tv = np.vstack([Xtr, Xva])
        y_tv = np.concatenate([data["y_train"], data["y_val"]])
        y_tv_oh = np.vstack([data["y_train_oh"], data["y_val_oh"]])
        model.fit_pseudo_inverse(
            torch.from_numpy(X_tv).float(),
            torch.from_numpy(y_tv_oh).float(),
            random_state=42,
            class_weights=class_weights(y_tv, n_cls),
            y_labels=torch.from_numpy(y_tv).long(),
            verbose=False,
        )

        pred = model.predict(torch.from_numpy(Xte).float()).cpu().numpy()
        ba_re = float(balanced_accuracy_score(data["y_test"], pred))
        ba_saved = float(res["Test_BA"])
        delta = abs(ba_re - ba_saved)
        print("%-18s %-24s BA_re=%.4f BA_saved=%.4f d=%.2e %s"
              % (ds, method, ba_re, ba_saved, delta, "OK" if delta <= 1e-3 else "MISMATCH"))

        names = [data["f_names"][i] for i in sel]
        _rng = np.random.default_rng(42)
        _bi = _rng.choice(len(X_tv), size=min(50, len(X_tv)), replace=False)
        bg = X_tv[_bi].copy()
        n_explain = min(100, len(Xte))
        X_ex = Xte[:n_explain].copy()

        def f(Xarr):
            return model.predict_proba(torch.from_numpy(np.asarray(Xarr, dtype=np.float32)).float()).cpu().numpy()

        ex = shap.KernelExplainer(f, bg)
        sv = ex.shap_values(X_ex, nsamples=min(200, 2 * len(sel) + 1))
        sv2 = to_2d(sv, n_cls)

        mean_abs = np.mean(np.abs(sv2), axis=0)
        total = float(mean_abs.sum()) + 1e-12
        order = np.argsort(mean_abs)[::-1]
        for rank, fi in enumerate(order, 1):
            rows.append({
                "Dataset": ds, "Method": method, "Seed": 42, "Rank": int(rank),
                "Feature": names[fi], "MeanAbs_SHAP": float(mean_abs[fi]),
                "Relative_Importance_pct": float(mean_abs[fi] / total * 100.0),
                "Test_BA": ba_re, "N_Features_Selected": int(len(sel)), "N_Classes": n_cls,
            })

        # TOPSIS ranking restricted to the same selected features
        topsis = {d["Feature"]: float(d["Score"]) for d in res.get("Full_Topsis", [])}
        if len(topsis) < len(names):
            topsis = {d["Feature"]: float(d["Score"]) for d in ns["topsis_ranking"](
                [res.get("sel_mask", [0] * data["n_feat"])], data["X"], data["y_labels"],
                data["f_names"])}
        sh_rank = {names[i]: rank for rank, i in enumerate(order, 1)}
        have = [n for n in names if n in topsis]
        topsis_top = sorted(have, key=lambda n: -topsis[n])
        sh_top = [n for n in [names[i] for i in order] if n in have]
        rho = float(spearmanr([topsis[n] for n in have], [-sh_rank[n] for n in have]).statistic) if len(have) >= 3 else float("nan")
        k = min(3, len(have))
        overlap = len(set(sh_top[:k]) & set(topsis_top[:k]))
        per_ds[ds] = {
            "method": method, "seed": 42, "n_features": int(len(sel)),
            "test_ba_retrained": ba_re, "test_ba_saved": ba_saved,
            "retrain_delta": delta, "rho": rho, "n_compared": len(have),
            "top3_overlap": overlap, "top3_k": k,
            "top1_match": bool(sh_top[:1] == topsis_top[:1]),
            "top_feature": names[order[0]],
            "shap_top3": sh_top[:k], "topsis_top3": topsis_top[:k],
            "runtime_s": round(time.time() - t0, 1),
        }

    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "shap_feature_ranking.csv"), index=False)

    rhos = [v["rho"] for v in per_ds.values() if v["rho"] == v["rho"]]
    overlaps = [v["top3_overlap"] for v in per_ds.values()]
    summary = {
        "n_datasets": len(per_ds),
        "rho_mean": float(np.mean(rhos)) if rhos else None,
        "rho_median": float(np.median(rhos)) if rhos else None,
        "rho_min": float(np.min(rhos)) if rhos else None,
        "rho_max": float(np.max(rhos)) if rhos else None,
        "rho_positive_datasets": int(sum(1 for r in rhos if r > 0)),
        "top3_overlap_mean": float(np.mean(overlaps)) if overlaps else None,
        "top1_matches": int(sum(1 for v in per_ds.values() if v["top1_match"])),
        "max_retrain_delta": float(max(v["retrain_delta"] for v in per_ds.values())) if per_ds else None,
        "per_dataset": per_ds,
    }
    with io.open(os.path.join(OUT, "shap_rho_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== SUMMARY ===")
    for k in ("n_datasets", "rho_mean", "rho_median", "rho_min", "rho_max",
              "rho_positive_datasets", "top3_overlap_mean", "top1_matches", "max_retrain_delta"):
        print("  %-22s %s" % (k, summary[k]))
    print("  -> %s" % OUT)


if __name__ == "__main__":
    main()
