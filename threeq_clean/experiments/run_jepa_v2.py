"""Experiments for the JEPA-style anti-collapse variant (threeq_clean/jepa.py), multi-seed and ablated.

Sub-commands (outputs under threeq_clean/results/jepa_v2/<sub-command>/):
  moons       Deep Two-Moons 2-16-8-2 collapse config, 60 epochs, seeds 0 1 2 3 42:
              baseline, VICReg (PR #1 settings), lateral (PR #1 settings), SIGReg, the JEPA method and
              its ablations.
  rescue      60 epochs baseline, then 60 more epochs with an anti-collapse method, same seeds.
  mnist-tune  784-500-10, 15 epochs, seed 0, validation accuracy only. Equal budget of 8 configs for
              VICReg and for the JEPA method; both share the reg_lr and reg-schedule axes.
  mnist       784-500-10, 15 epochs, seeds 0 1 2, using the configs selected by mnist-tune.
  mnist-deep  784-500-256-10, 12 epochs, seeds 0 1 2, same selected configs (no separate tuning).

Usage (repo root):
  .venv/bin/python threeq_clean/experiments/run_jepa_v2.py moons
  .venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist-tune --workers 6
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.anti_collapse import SinglePhaseLateralEntropyDrive, VICRegHook  # noqa: E402
from threeq_clean.datasets import load_mnist_datasets, make_two_moons_datasets  # noqa: E402
from threeq_clean.jepa import JEPAConfig, JEPAThreeQNetwork, SIGRegHook  # noqa: E402
from threeq_clean.model import ThreeQNetwork  # noqa: E402
from threeq_clean.train import (  # noqa: E402
    evaluate_dataset,
    save_history_csv,
    seed_everything,
    train_model,
)

OUT_ROOT = REPO_ROOT / "threeq_clean" / "results" / "jepa_v2"
SEEDS_MOONS = [0, 1, 2, 3, 42]
SEEDS_MNIST = [0, 1, 2]


def rel(p: Path) -> str:
    """Repo-relative path (never an absolute path in saved JSON)."""
    path = Path(p).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

MOONS_BASE = dict(
    dims=[2, 16, 8, 2], lr_ff=0.05, lr_fb=0.05, update_u_with="mean", update_scheme="sequential",
    num_inference_steps=25, activation="relu", output_activation="identity", use_gating=False,
    weight_init="xavier_uniform", init_scale=0.35,
)
# PR #1 Exp 1 settings; the JEPA method reuses them for its statistics term.
MOONS_HP = dict(
    lam_var=1.0, lam_cov=0.5, target_std=0.2, reg_lr=0.05,
    augment="noise", aug_strength=0.1, ema_decay=0.99, predictor_lr=0.05, w_pred=1.0,
    lateral=dict(strength=0.08, ema_decay=0.95, epsilon=0.1),
    # SIGReg: picked from a 9-config pilot scored on the moons test split (no val split exists),
    # so its moons numbers are optimistic.
    sig_std=0.5, sig_center=True, sig_reg_lr=0.05,
)


def mnist_base(dims: list[int], *, hidden_gating: bool = False, gate_reg_signal: bool = False) -> dict[str, Any]:
    n = len(dims) - 1
    return dict(
        dims=dims, lr_ff=[0.005] * n, lr_fb=[0.001] * n, gamma_f=0.5, gamma_b=0.5,
        update_u_with="increment", update_scheme="sequential", x_lr=0.6, x_lr_stop=0.02,
        x_lr_rule="divide_by_slow_loop_index", x_lr_decay_multiplier=0.01, num_inference_steps=20,
        activation="relu", output_activation="relu",
        use_gating=hidden_gating, gate_output=(not hidden_gating),
        gate_reg_signal=gate_reg_signal,
        weight_init="xavier_uniform",
    )


METHODS = {
    "baseline": "3Q, no anti-collapse term",
    "vicreg": "VICRegHook (variance + covariance)",
    "lateral": "SinglePhaseLateralEntropyDrive",
    "sigreg": "SIGRegHook alone (LeJEPA regulariser)",
    "jepa": "JEPA method: 2 views + predictor + EMA target + VICReg V/C",
    "jepa_no_pred": "ablation: 2 views + VICReg, no prediction term",
    "jepa_no_ema": "ablation: target = stop-grad relaxed state of the other view",
    "jepa_no_predictor": "ablation: P fixed to I",
    "jepa_no_vicreg": "ablation: 2 views + predictor + EMA target, no V/C term",
    "jepa_sigreg": "variant: SIGReg instead of VICReg V/C",
}


def build_model(method: str, base_kw: dict[str, Any], hp: dict[str, Any], seed: int) -> ThreeQNetwork:
    def vic() -> VICRegHook:
        return VICRegHook(lam_var=hp["lam_var"], lam_cov=hp["lam_cov"], target_std=hp["target_std"])

    def sig() -> SIGRegHook:
        return SIGRegHook(target_std=hp["sig_std"], center=hp["sig_center"], seed=seed + 1)

    def jcfg(**over: Any) -> JEPAConfig:
        kw = dict(
            augment=hp["augment"], aug_strength=hp["aug_strength"], ema_decay=hp["ema_decay"],
            predictor_lr=hp["predictor_lr"], w_pred=hp["w_pred"], seed=seed,
        )
        kw.update(over)
        return JEPAConfig(**kw)

    if method == "baseline":
        return ThreeQNetwork(**base_kw, seed=seed)
    if method == "vicreg":
        return ThreeQNetwork(**base_kw, reg_fn=vic(), reg_lr=hp["reg_lr"], seed=seed)
    if method == "lateral":
        lat = hp["lateral"]
        return ThreeQNetwork(
            **base_kw, dynamics_fn=SinglePhaseLateralEntropyDrive(base_kw["dims"], **lat), seed=seed
        )
    if method == "sigreg":
        return ThreeQNetwork(**base_kw, reg_fn=sig(), reg_lr=hp["sig_reg_lr"], seed=seed)
    jepa_variants = {
        "jepa": (jcfg(), vic, "reg_lr"),
        "jepa_no_pred": (jcfg(w_pred=0.0), vic, "reg_lr"),
        "jepa_no_ema": (jcfg(target_mode="online"), vic, "reg_lr"),
        "jepa_no_predictor": (jcfg(predictor="identity"), vic, "reg_lr"),
        "jepa_no_vicreg": (jcfg(), None, "reg_lr"),
        "jepa_sigreg": (jcfg(), sig, "sig_reg_lr"),
    }
    if method not in jepa_variants:
        raise ValueError(f"unknown method {method!r}")
    cfg, stat, lr_key = jepa_variants[method]
    return JEPAThreeQNetwork(
        **base_kw, jepa=cfg, stat_reg=stat() if stat is not None else None, reg_lr=hp[lr_key], seed=seed
    )


# ---------------------------------------------------------------------------
# Two-Moons tasks
# ---------------------------------------------------------------------------


def _moons_last(h: list[dict[str, Any]]) -> dict[str, Any]:
    r = h[-1]
    return {
        "test_acc": r["test_acc"], "train_acc": r["train_acc"], "dead": r["dead_neuron_ratio"],
        "zero": r["zero_activation_ratio"], "var": r["activation_variance"],
        "angle": r["wf_wb_angle_deg"], "energy": r["clamped_energy"],
        "peak_test_acc": max(x["test_acc"] for x in h),
    }


def task_moons(method: str, seed: int, out_dir: str, epochs: int = 60) -> dict[str, Any]:
    torch.set_num_threads(1)
    seed_everything(seed)
    b = make_two_moons_datasets(n_samples=400, noise=0.12, test_size=0.25, seed=seed, one_hot=True)
    model = build_model(method, MOONS_BASE, MOONS_HP, seed)
    t0 = time.perf_counter()
    h = train_model(model, b.x_train, b.y_train, x_test=b.x_test, y_test=b.y_test, epochs=epochs,
                    batch_size=16, shuffle=True, seed=seed, verbose=False)
    csv = save_history_csv(h, Path(out_dir) / f"{method}_s{seed}.csv")
    return {"method": method, "seed": seed, **_moons_last(h), "sec": time.perf_counter() - t0, "csv": rel(csv)}


def task_rescue(method: str, seed: int, out_dir: str, epochs: int = 60) -> dict[str, Any]:
    torch.set_num_threads(1)
    seed_everything(seed)
    b = make_two_moons_datasets(n_samples=400, noise=0.12, test_size=0.25, seed=seed, one_hot=True)
    base = build_model("baseline", MOONS_BASE, MOONS_HP, seed)
    h0 = train_model(base, b.x_train, b.y_train, x_test=b.x_test, y_test=b.y_test, epochs=epochs,
                     batch_size=16, shuffle=True, seed=seed, verbose=False)
    model = build_model(method, MOONS_BASE, MOONS_HP, seed)
    model.load_state_dict(base.state_dict())
    if isinstance(model, JEPAThreeQNetwork):
        model.reset_targets()
    seed_everything(seed)
    h1 = train_model(model, b.x_train, b.y_train, x_test=b.x_test, y_test=b.y_test, epochs=epochs,
                     batch_size=16, shuffle=True, seed=seed, verbose=False)
    csv = save_history_csv(h1, Path(out_dir) / f"{method}_s{seed}.csv")
    return {
        "method": method, "seed": seed, "before": _moons_last(h0), **_moons_last(h1), "csv": rel(csv),
    }


# ---------------------------------------------------------------------------
# MNIST tasks
# ---------------------------------------------------------------------------

MNIST_HP_DEFAULT = dict(
    lam_var=1.0, lam_cov=0.1, target_std=0.25, reg_lr=0.003, reg_decay=False,
    augment="mask", aug_strength=0.25, ema_decay=0.99, predictor_lr=0.05, w_pred=1.0,
    sig_std=0.25, sig_center=True, sig_reg_lr=0.003,
    lateral=dict(strength=0.03, ema_decay=0.99, epsilon=0.1),
)


def task_mnist(
    method: str, seed: int, hp: dict[str, Any], dims: list[int], epochs: int, out_dir: str,
    tag: str, threads: int, with_test: bool = True, hidden_gating: bool = False,
    gate_reg_signal: bool = False,
) -> dict[str, Any]:
    result_path = Path(out_dir) / f"{tag}_{method}_s{seed}.json"
    if result_path.exists():  # resume: a finished run is not recomputed
        return json.loads(result_path.read_text())
    torch.set_num_threads(threads)
    seed_everything(seed)
    b = load_mnist_datasets(n_val=10000, val_split_seed=0, one_hot=True)
    base_kw = mnist_base(dims, hidden_gating=hidden_gating, gate_reg_signal=gate_reg_signal)
    model = build_model(method, base_kw, hp, seed)
    n_conn = len(dims) - 1
    base_reg_lr = model.reg_lr
    gen = torch.Generator().manual_seed(seed)
    n_train = b.x_train.shape[0]
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        d = 0.95 ** (ep - 1)
        lff, lfb = [0.005 * d] * n_conn, [0.001 * d] * n_conn
        if hp.get("reg_decay") and base_reg_lr is not None:
            model.reg_lr = base_reg_lr * d
        perm = torch.randperm(n_train, generator=gen)
        e_sum = 0.0
        for s in range(0, n_train, 20):
            idx = perm[s : s + 20]
            e_sum += model.learn(b.x_train[idx], b.y_train[idx], lr_ff=lff, lr_fb=lfb) * idx.numel()
        row: dict[str, Any] = {"epoch": ep, "sec": round(time.perf_counter() - t0, 1),
                               "clamped_energy": e_sum / n_train}
        row["val_acc"] = evaluate_dataset(model, b.x_val, b.y_val, batch_size=1000,
                                          collect_diagnostics=False)["accuracy"]
        if with_test:
            te = evaluate_dataset(model, b.x_test, b.y_test, batch_size=1000, collect_diagnostics=True)
            row.update(test_acc=te["accuracy"], dead=te["dead_neuron_ratio"],
                       zero=te["zero_activation_ratio"], var=te["activation_variance"])
            diag = te["diagnostics"]
            # W_f/W_b angle over hidden-layer pairs only (l >= 1), as in the official code
            pairs = [w for w in diag.weight_pairs if w.layer_index >= 1]
            row["angle"] = sum(w.wf_wb_angle_deg for w in pairs) / max(len(pairs), 1)
            for hm in diag.hidden_layers:
                row[f"h{hm.layer_index}_dead"] = hm.dead_neuron_ratio
                row[f"h{hm.layer_index}_var"] = hm.activation_variance
        rows.append(row)
        print(f"[{tag} {method} s{seed}] ep{ep} val={row['val_acc']:.4f}"
              + (f" test={row['test_acc']:.4f}" if with_test else "") + f" {row['sec']}s", flush=True)
    csv = save_history_csv(rows, Path(out_dir) / f"{tag}_{method}_s{seed}.csv")
    best = max(rows, key=lambda r: r["val_acc"])
    out = {"method": method, "seed": seed, "tag": tag, "hp": {k: v for k, v in hp.items() if k != "lateral"},
           "final_val": rows[-1]["val_acc"], "best_val": best["val_acc"], "best_val_epoch": best["epoch"],
           "sec": rows[-1]["sec"], "csv": rel(csv)}
    if with_test:
        last = rows[-1]
        train_acc = evaluate_dataset(model, b.x_train, b.y_train, batch_size=1000,
                                     collect_diagnostics=False)["accuracy"]
        out.update(final_test=last["test_acc"], test_at_best_val=best["test_acc"], train_acc=train_acc,
                   dead=last["dead"], zero=last["zero"], var=last["var"], angle=last["angle"])
    result_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Driver helpers
# ---------------------------------------------------------------------------


def run_pool(fn, jobs: list[tuple], workers: int) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return pool.starmap(fn, jobs)


def mean_std(vals: list[float]) -> tuple[float, float]:
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def summarize(results: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by.setdefault(r["method"], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for m, rs in by.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        out[m] = {"seeds": [r["seed"] for r in rs]}
        for k in keys:
            vals = [r[k] for r in rs]
            mu, sd = mean_std(vals)
            out[m][k] = {"mean": mu, "std": sd, "per_seed": vals}
    return out


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def tune_grid() -> list[tuple[str, dict[str, Any]]]:
    """8 configs for VICReg and 8 for the JEPA method. Shared axes: reg_lr x reg schedule.
    Method-specific axis: VICReg target_std; JEPA aug_strength (its V/C term keeps PR #1 settings)."""
    grid: list[tuple[str, dict[str, Any]]] = []
    for reg_lr in (0.001, 0.003):
        for decay in (False, True):
            for ts in (0.15, 0.25):
                grid.append(("vicreg", {**MNIST_HP_DEFAULT, "reg_lr": reg_lr, "reg_decay": decay, "target_std": ts}))
            for aug in (0.1, 0.25):
                grid.append(("jepa", {**MNIST_HP_DEFAULT, "reg_lr": reg_lr, "reg_decay": decay, "aug_strength": aug}))
    return grid


def _pm(stat: dict[str, Any], pct: bool = True, digits: int = 1) -> str:
    if pct:
        return f"{stat['mean'] * 100:.{digits}f} ± {stat['std'] * 100:.{digits}f}"
    return f"{stat['mean']:.2e}"


def print_tables() -> None:
    """Print the markdown result tables used in results/jepa_v2/summary.md from the saved JSON files."""
    p = OUT_ROOT / "moons" / "summary.json"
    if p.exists():
        sm = json.loads(p.read_text())["summary"]
        print("| method | test acc % (mean ± sd) | per seed (0,1,2,3,42) | dead % | hidden var |")
        print("|---|---|---|---|---|")
        for m, s in sm.items():
            per = ", ".join(f"{v * 100:.0f}" for v in s["test_acc"]["per_seed"])
            print(f"| {m} | {_pm(s['test_acc'])} | {per} | {s['dead']['mean'] * 100:.0f} | {_pm(s['var'], False)} |")
        print()
    p = OUT_ROOT / "rescue" / "summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        before = [r["before"]["test_acc"] for r in d["runs"] if r["method"] == d["runs"][0]["method"]]
        print(f"Collapsed start (baseline after 60 epochs): test {statistics.mean(before) * 100:.1f}%")
        print()
        print("| method for epochs 61-120 | test acc % (mean ± sd) | per seed (0,1,2,3,42) | dead % |")
        print("|---|---|---|---|")
        for m, s in d["summary"].items():
            per = ", ".join(f"{v * 100:.0f}" for v in s["test_acc"]["per_seed"])
            print(f"| {m} | {_pm(s['test_acc'])} | {per} | {s['dead']['mean'] * 100:.0f} |")
        print()
    p = OUT_ROOT / "mnist-tune" / "summary.json"
    if p.exists():
        d = json.loads(p.read_text())
        print("| config | method | reg_lr | reg decays with lr | target_std | aug (mask p) | final val % | best val % (epoch) |")
        print("|---|---|---|---|---|---|---|---|")
        for r in sorted(d["runs"], key=lambda r: (r["method"], -r["final_val"])):
            hp = r["hp"]
            sel = " **selected**" if d["selected"][r["method"]]["tag"] == r["tag"] else ""
            ts = hp["target_std"]
            aug = hp["aug_strength"] if r["method"] == "jepa" else "-"
            print(f"| {r['tag']}{sel} | {r['method']} | {hp['reg_lr']} | {hp['reg_decay']} | {ts} | {aug} | "
                  f"{r['final_val'] * 100:.2f} | {r['best_val'] * 100:.2f} ({r['best_val_epoch']}) |")
        print()
    for name in (
        "mnist", "mnist-ablations", "mnist-deep",
        "mnist-hidden-gate", "mnist-deep-hidden-gate",
        "mnist-hidden-gate-reg-gated", "mnist-deep-hidden-gate-reg-gated",
    ):
        p = OUT_ROOT / name / "summary.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        print(f"{name}: dims {d['dims']}, {d['epochs']} epochs, seeds {next(iter(d['summary'].values()))['seeds']}")
        print()
        print("| method | final test % | test % at best-val epoch | final train % | dead % | zero % | hidden var | W_f/W_b angle ° (l≥1) |")
        print("|---|---|---|---|---|---|---|---|")
        for m, s in d["summary"].items():
            ang = f"{s['angle']['mean']:.1f}" if s["angle"]["per_seed"] and s["angle"]["mean"] else "-"
            print(f"| {m} | {_pm(s['final_test'], digits=2)} | {_pm(s['test_at_best_val'], digits=2)} | "
                  f"{_pm(s['train_acc'], digits=2)} | {s['dead']['mean'] * 100:.1f} | {s['zero']['mean'] * 100:.1f} | "
                  f"{_pm(s['var'], False)} | {ang} |")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["moons", "rescue", "mnist-tune", "mnist", "mnist-deep", "tables"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=3, help="torch threads per MNIST worker")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--out-name", default=None, help="output sub-directory (default: the sub-command name)")
    ap.add_argument("--hidden-gating", action="store_true",
                    help="MNIST only: gate hidden-layer weight updates by f'(x) while leaving output layer ungated")
    ap.add_argument("--gate-reg-signal", action="store_true",
                    help="MNIST only: also gate reg_fn signals by f'(x) when --hidden-gating is enabled")
    args = ap.parse_args()

    if args.cmd == "tables":
        print_tables()
        return
    out = OUT_ROOT / (args.out_name or args.cmd)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.cmd in ("moons", "rescue"):
        default = (["baseline", "vicreg", "lateral", "sigreg", "jepa", "jepa_no_pred", "jepa_no_ema",
                    "jepa_no_predictor", "jepa_no_vicreg", "jepa_sigreg"] if args.cmd == "moons"
                   else ["vicreg", "sigreg", "jepa", "jepa_no_vicreg", "jepa_no_pred"])
        methods = args.methods or default
        seeds = args.seeds or SEEDS_MOONS
        fn = task_moons if args.cmd == "moons" else task_rescue
        res = run_pool(fn, [(m, s, str(out)) for m in methods for s in seeds], args.workers)
        keys = ["test_acc", "dead", "var", "angle", "peak_test_acc"]
        payload = {"config": {"base": MOONS_BASE, "hp": MOONS_HP, "epochs": 60, "batch_size": 16},
                   "summary": summarize(res, keys), "runs": res}
        save_json(payload, out / "summary.json")
        for m, s in payload["summary"].items():
            print(f"{m:20s} test {s['test_acc']['mean']:.1%} ± {s['test_acc']['std']:.1%} "
                  f"{[round(v * 100) for v in s['test_acc']['per_seed']]} dead {s['dead']['mean']:.0%}")

    elif args.cmd == "mnist-tune":
        jobs = [(m, 0, hp, [784, 500, 10], 15, str(out), f"cfg{i}", args.threads, False,
                 args.hidden_gating, args.gate_reg_signal)
                for i, (m, hp) in enumerate(tune_grid())]
        res = run_pool(task_mnist, jobs, args.workers)
        best: dict[str, dict[str, Any]] = {}
        for r in res:
            if r["method"] not in best or r["final_val"] > best[r["method"]]["final_val"]:
                best[r["method"]] = r
        save_json({"selection_rule": "highest validation accuracy at the final (15th) epoch, seed 0",
                   "runs": res, "selected": best}, out / "summary.json")
        for r in sorted(res, key=lambda r: (r["method"], -r["final_val"])):
            hp = r["hp"]
            print(f"{r['tag']:6s} {r['method']:7s} reg_lr={hp['reg_lr']} decay={hp['reg_decay']} "
                  f"std={hp['target_std']} aug={hp['aug_strength']} | final_val={r['final_val']:.4f} "
                  f"best_val={r['best_val']:.4f}@{r['best_val_epoch']}")

    else:
        tuned = json.loads((OUT_ROOT / "mnist-tune" / "summary.json").read_text())["selected"]
        dims, epochs = ([784, 500, 10], 15) if args.cmd == "mnist" else ([784, 500, 256, 10], 12)
        default = (["baseline", "vicreg", "jepa", "jepa_no_pred", "jepa_no_ema", "jepa_no_predictor",
                    "jepa_no_vicreg"] if args.cmd == "mnist" else ["baseline", "vicreg", "jepa", "jepa_no_vicreg"])
        methods = args.methods or default
        seeds = args.seeds or SEEDS_MNIST

        def hp_for(m: str) -> dict[str, Any]:
            if m == "vicreg":
                return tuned["vicreg"]["hp"]
            if m.startswith("jepa"):
                return tuned["jepa"]["hp"]
            return dict(MNIST_HP_DEFAULT)

        jobs = []
        for m in methods:
            hp = {**MNIST_HP_DEFAULT, **hp_for(m)}
            jobs += [(m, s, hp, dims, epochs, str(out), args.cmd, args.threads, True,
                      args.hidden_gating, args.gate_reg_signal) for s in seeds]
        res = run_pool(task_mnist, jobs, args.workers)
        keys = ["final_test", "test_at_best_val", "best_val", "final_val", "train_acc", "dead", "zero",
                "var", "angle", "sec"]
        save_json({"dims": dims, "epochs": epochs, "hidden_gating": args.hidden_gating,
                   "gate_reg_signal": args.gate_reg_signal,
                   "hp_source": rel(OUT_ROOT / "mnist-tune" / "summary.json"),
                   "summary": summarize(res, keys), "runs": res}, out / "summary.json")
        for m, s in summarize(res, keys).items():
            print(f"{m:18s} final_test {s['final_test']['mean']:.2%} ± {s['final_test']['std']:.2%} | "
                  f"test@best_val {s['test_at_best_val']['mean']:.2%} | dead {s['dead']['mean']:.1%} "
                  f"zero {s['zero']['mean']:.1%} var {s['var']['mean']:.2e} | {s['sec']['mean']:.0f}s")

    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
