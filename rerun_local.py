# -*- coding: utf-8 -*-
"""Local re-run with three corrections:
   1) Cardiotocography: CLASS dropped from X (NSP remains the target)
   2) elimination-dispersal interval set to 5 so the operator is actually triggered
   3) a textbook BFO class is supplied (the notebooks reference BFO in
      build_metaheuristic but never define it)
Usage: python -X utf8 rerun_local.py [--datasets A,B] [--seeds 42,123]
"""
import json, io, os, sys, time, traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ROOT, "notebook-proposed-models.ipynb")
OUT_DIR = os.path.join(ROOT, "RESULTS_rerun")
TASK_JSON = os.path.join(OUT_DIR, "raw_results_local.json")

BFO_SRC = '''
class BFO:
    """Standard Bacterial Foraging Optimization (chemotaxis, reproduction,
    elimination-dispersal) with the same call signature as the other
    metaheuristics in this notebook."""

    def __init__(self, dim, n_agents=10, max_iter=10, chem_steps=3, swim_steps=2,
                 step_size=0.2, p_ed=0.15, rep_interval=5, ed_interval=10,
                 archive_size=20, bounds=(-5, 5), seed=42, **kw):
        self.dim = int(dim)
        self.n_agents = int(n_agents)
        self.max_iter = int(max_iter)
        self.chem_steps = max(1, int(chem_steps))
        self.swim_steps = max(1, int(swim_steps))
        self.step_size = float(step_size)
        self.p_ed = float(p_ed)
        self.rep_interval = max(1, int(rep_interval))
        self.ed_interval = max(1, int(ed_interval))
        self.archive_size = int(archive_size)
        self.bounds = bounds
        self.seed = seed
        self.history = []
        self.n_dispersal_events = 0

    def run(self, evaluate):
        rng = np.random.RandomState(self.seed)
        X = rng.uniform(*self.bounds, (self.n_agents, self.dim))
        fitness = np.array([evaluate(X[i]) for i in range(self.n_agents)])
        b = int(np.argmax(fitness))
        best_pos, best_fit = X[b].copy(), float(fitness[b])
        self.history = [best_fit]

        for gen in range(self.max_iter):
            for i in range(self.n_agents):
                cur_pos, cur_fit = X[i].copy(), fitness[i]
                for _ in range(self.chem_steps):
                    delta = random_unit_vector(self.dim) * self.step_size
                    x_new = np.clip(cur_pos + delta, *self.bounds)
                    f_new = evaluate(x_new)
                    if f_new > cur_fit:
                        direction = x_new - cur_pos
                        nrm = np.linalg.norm(direction)
                        if nrm > 1e-10:
                            sv = direction / nrm * self.step_size
                            for s in range(1, self.swim_steps):
                                cand = np.clip(x_new + sv, *self.bounds)
                                f_cand = evaluate(cand)
                                if f_cand > f_new:
                                    x_new, f_new = cand, f_cand
                                else:
                                    break
                        cur_pos, cur_fit = x_new, f_new
                X[i], fitness[i] = cur_pos, cur_fit
                if cur_fit > best_fit:
                    best_pos, best_fit = cur_pos.copy(), cur_fit

            if (gen + 1) % self.rep_interval == 0:
                order = np.argsort(fitness)[::-1]
                keep = max(1, self.n_agents // 2)
                X[:keep] = X[order[:keep]].copy()
                fitness[:keep] = fitness[order[:keep]].copy()
                for i in range(keep, self.n_agents):
                    X[i] = np.clip(X[i % keep] + rng.randn(self.dim) * 0.1, *self.bounds)
                    fitness[i] = evaluate(X[i])

            if (gen + 1) % self.ed_interval == 0:
                self.n_dispersal_events += 1
                for i in range(self.n_agents):
                    if rng.rand() < self.p_ed:
                        X[i] = rng.uniform(*self.bounds, self.dim)
                        fitness[i] = evaluate(X[i])

            self.history.append(float(best_fit))
        return best_pos, best_fit, self.history
'''


def build_namespace():
    nb = json.load(io.open(NB, encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]

    cfg = cells[2]
    cfg = cfg.replace("SCRIPTS_DIR    = '/kaggle/input/datasets/abbastalebi/'",
                      "SCRIPTS_DIR    = r'%s'" % ROOT)
    cfg = cfg.replace("DATA_DIR       = os.path.join(SCRIPTS_DIR, 'data-1')",
                      "DATA_DIR       = os.path.join(SCRIPTS_DIR, 'data')")
    cfg = cfg.replace("    RESULTS_DIR = os.path.join(SCRIPTS_DIR, 'results')",
                      "    RESULTS_DIR = r'%s'" % OUT_DIR)
    import re
    cfg = re.sub(r"MH_ED_INTERVAL\s*=\s*\d+", "MH_ED_INTERVAL  = 5", cfg)

    util = cells[13]
    old = "    X_df = df.iloc[:, :-1].copy()\n    y_col = df.iloc[:, -1].copy()"
    new = (
        "    y_col = df.iloc[:, -1].copy()\n"
        "    X_df = df.iloc[:, :-1].copy()\n"
        "    if 'CLASS' in X_df.columns and str(df.columns[-1]).strip().upper() != 'CLASS':\n"
        "        X_df = X_df.drop(columns=['CLASS'])\n"
    )
    if old not in util:
        raise RuntimeError("load_dataset pattern not found")
    util = util.replace(old, new, 1)

    ns = {"__name__": "__bootstrap__"}
    for idx in (2, 4, 6, 8, 10, 11):
        exec(compile(cells[idx], "<cell%d>" % idx, "exec"), ns)
    ns["SCRIPTS_DIR"] = ROOT
    ns["DATA_DIR"] = os.path.join(ROOT, "data")
    exec(compile(cfg, "<config>", "exec"), ns)
    ns["RESULTS_DIR"] = OUT_DIR
    ns["RAW_JSON_PATH"] = TASK_JSON
    exec(compile(util, "<utils>", "exec"), ns)
    exec(compile(BFO_SRC, "<bfo>", "exec"), ns)
    for idx in (15, 17, 19):
        exec(compile(cells[idx], "<cell%d>" % idx, "exec"), ns)
    return ns


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ns = build_namespace()
    run_one = ns["run_one"]
    run_tpopt_with_fs = ns["run_tpopt_with_fs"]
    to_json = ns["result_to_jsonable"]
    DATASETS = ns["DATASETS"]
    print("ED interval:", ns["MH_ED_INTERVAL"], "| results ->", OUT_DIR)

    argv = sys.argv[1:]
    ds_filter = argv[argv.index("--datasets") + 1].split(",") if "--datasets" in argv else None
    seeds = [int(s) for s in argv[argv.index("--seeds") + 1].split(",")] if "--seeds" in argv else [42, 123, 456, 789, 1011]
    skip_tpot = "--no-tpot" in argv

    methods = [("BFO+EnsembleRVFL", "BFO"), ("WUTP+EnsembleRVFL", "WUTP"),
               ("BFO+WUTP+EnsembleRVFL", "BFO+WUTP")]
    results = {}
    if os.path.exists(TASK_JSON):
        try:
            results = json.load(io.open(TASK_JSON, encoding="utf-8"))
        except ValueError:
            results = {}

    items = [d for d in DATASETS if ds_filter is None or d in ds_filter]
    total = len(items) * len(seeds) * (4 if not skip_tpot else 3)
    done = 0
    t_start = time.time()

    for ds in items:
        path = DATASETS[ds]
        for seed in seeds:
            for label, mh in methods:
                key = "%s__%s__seed%d" % (ds, label, seed)
                if key in results and "error" not in results[key]:
                    done += 1
                    continue
                ts = time.time()
                try:
                    res = run_one(label, mh, "EnsembleRVFL", path, seed=seed)
                    results[key] = to_json(res)
                    print("[%d/%d] %s BA=%.4f (%.1fs)" % (done + 1, total, key, res["BA"], time.time() - ts), flush=True)
                except Exception as exc:
                    print("[%d/%d] %s ERROR %s" % (done + 1, total, key, exc), flush=True)
                    traceback.print_exc()
                    results[key] = {"error": str(exc)}
                done += 1
                json.dump(results, io.open(TASK_JSON, "w", encoding="utf-8"), indent=2, default=str)

            if skip_tpot:
                continue
            key = "%s__MOGAHHO+TPOPT__seed%d" % (ds, seed)
            if key in results and "error" not in results[key]:
                done += 1
                continue
            ts = time.time()
            try:
                res = run_tpopt_with_fs("MOGAHHO", path, seed=seed, max_time_mins=5)
                results[key] = to_json(res)
                print("[%d/%d] %s BA=%.4f (%.1fs)" % (done + 1, total, key, res["BA"], time.time() - ts), flush=True)
            except Exception as exc:
                print("[%d/%d] %s ERROR %s" % (done + 1, total, key, exc), flush=True)
                traceback.print_exc()
                results[key] = {"error": str(exc)}
            done += 1
            json.dump(results, io.open(TASK_JSON, "w", encoding="utf-8"), indent=2, default=str)

    print("TOTAL %.1f min | %d records" % ((time.time() - t_start) / 60.0, len(results)))


if __name__ == "__main__":
    main()
