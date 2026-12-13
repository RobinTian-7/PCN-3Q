"""Same-scale comparison: BP vs linear / nonlinear PCN vs linear / nonlinear 3Q.

Every method sees the same task: same layer sizes, data split, epochs, batch size, batch
order (torch DataLoader shuffled with the run seed, as train.py does), epoch learning-rate
decay and seeds. Each method's learning rate is picked on held-out data only, by the same
rule for every method: a 4-value grid (x3 spacing); if the best value sits at an edge, one
more value x3 beyond it, at most twice. The final runs then use that value.

Selection data
  xor(_bias)        4 points, no held-out set exists: mean final training accuracy, then MSE,
                    over the 3 seeds
  moons, deep_moons 75/25 stratified split of each seed's training set (test set untouched),
  (and *_bias)      mean final val accuracy, then val MSE, over the 3 seeds
  mnist             official 10k validation split, 3-epoch runs at seed 0
  mnist_deep        reuses the learning rates chosen on mnist (784-500-10)

*_bias tasks give every method a learned bias (3Q: ThreeQNetwork(bias=True)); the plain tasks
are bias-free like the committed 3Q configs.

Usage (from the repo root):
  .venv/bin/python threeq_clean/experiments/run_baselines.py --tasks xor moons deep_moons --threads 1
  .venv/bin/python threeq_clean/experiments/run_baselines.py --tasks mnist --threads 4
  .venv/bin/python threeq_clean/experiments/run_baselines.py --summarize

  --stage tune|final|all, --methods m1 m2, --seeds 0 1 2, --lr method=value (skip tuning),
  --plugin some.module (a module that calls threeq_clean.baselines.register_method).
Finished runs are cached as JSON and skipped on rerun; pass --force to redo them.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from threeq_clean.baselines import METHODS, TASKS, MethodSpec, TaskSpec  # noqa: E402
from threeq_clean.baselines.registry import GRID_STEP, MAX_EXTENSIONS  # noqa: E402
from threeq_clean.datasets import load_mnist_datasets, make_two_moons_datasets, make_xor_dataset  # noqa: E402
from threeq_clean.diagnostics import compute_layer_activity_metrics  # noqa: E402
from threeq_clean.train import predictions_to_classes, seed_everything, targets_to_classes  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "threeq_clean" / "results" / "baselines"
EVAL_BS = 512


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- data
_MNIST_CACHE: dict[str, Any] = {}


def load_data(task: TaskSpec, seed: int, data_dir: str | None) -> dict[str, torch.Tensor | None]:
    if task.dataset == "xor":
        b = make_xor_dataset(centered=True, one_hot=False)
        return dict(x_train=b.x_train, y_train=b.y_train, x_val=None, y_val=None, x_test=b.x_test, y_test=b.y_test)
    if task.dataset == "moons":
        b = make_two_moons_datasets(n_samples=400, noise=0.12, test_size=0.25, seed=seed, one_hot=True)
        return dict(x_train=b.x_train, y_train=b.y_train, x_val=None, y_val=None, x_test=b.x_test, y_test=b.y_test)
    if task.dataset == "mnist":
        if "b" not in _MNIST_CACHE:
            _MNIST_CACHE["b"] = load_mnist_datasets(data_dir=data_dir, n_val=10000, val_split_seed=0, one_hot=True)
        b = _MNIST_CACHE["b"]
        return dict(x_train=b.x_train, y_train=b.y_train, x_val=b.x_val, y_val=b.y_val, x_test=b.x_test, y_test=b.y_test)
    raise ValueError(task.dataset)


def tuning_data(task: TaskSpec, seed: int, data_dir: str | None) -> dict[str, torch.Tensor]:
    d = load_data(task, seed, data_dir)
    if task.dataset == "xor":
        return dict(x_train=d["x_train"], y_train=d["y_train"], x_val=d["x_train"], y_val=d["y_train"])
    if task.dataset == "moons":
        from sklearn.model_selection import train_test_split

        idx = np.arange(d["x_train"].shape[0])
        labels = d["y_train"].argmax(dim=1).numpy()
        tr, va = train_test_split(idx, test_size=0.25, random_state=0, stratify=labels)
        tr, va = torch.from_numpy(np.sort(tr)), torch.from_numpy(np.sort(va))
        return dict(x_train=d["x_train"][tr], y_train=d["y_train"][tr], x_val=d["x_train"][va], y_val=d["y_train"][va])
    return dict(x_train=d["x_train"], y_train=d["y_train"], x_val=d["x_val"], y_val=d["y_val"])


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(learner: Any, x: torch.Tensor, y: torch.Tensor, *, want_hidden: bool) -> dict[str, Any]:
    outs: list[torch.Tensor] = []
    hidden_chunks: list[list[torch.Tensor]] | None = None
    for i in range(0, x.shape[0], EVAL_BS):
        out, hidden = learner.forward_eval(x[i : i + EVAL_BS])
        outs.append(out.detach().cpu().float())
        if want_hidden:
            if hidden_chunks is None:
                hidden_chunks = [[] for _ in hidden]
            for l, h in enumerate(hidden):
                hidden_chunks[l].append(h.detach().cpu().float().clone())
    preds = torch.cat(outs)
    finite = bool(torch.isfinite(preds).all())
    preds = torch.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
    y = y.float()
    res: dict[str, Any] = {
        "acc": float((predictions_to_classes(preds) == targets_to_classes(y)).float().mean()),
        "mse": float(((preds - y) ** 2).mean()) if finite else float("inf"),
        "finite": finite,
    }
    if want_hidden and hidden_chunks:
        metrics = [compute_layer_activity_metrics(torch.cat(c), l + 1) for l, c in enumerate(hidden_chunks)]
        res["zero_ratio"] = float(np.mean([m.zero_activation_ratio for m in metrics]))
        res["dead_ratio"] = float(np.mean([m.dead_neuron_ratio for m in metrics]))
        res["act_var"] = float(np.mean([m.activation_variance for m in metrics]))
        for m in metrics:
            res[f"h{m.layer_index}_dead"] = m.dead_neuron_ratio
            res[f"h{m.layer_index}_zero"] = m.zero_activation_ratio
    return res


def train_run(
    spec: MethodSpec,
    task: TaskSpec,
    lr: float,
    seed: int,
    data: dict[str, torch.Tensor | None],
    *,
    epochs: int,
    final: bool,
    log_prefix: str = "",
) -> dict[str, Any]:
    seed_everything(seed)
    learner = spec.build(task, lr, seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(data["x_train"], data["y_train"]),
        batch_size=task.batch_size,
        shuffle=task.shuffle,
        generator=gen if task.shuffle else None,
    )
    history: list[dict[str, Any]] = []
    diverged = False
    t0 = time.perf_counter()
    big = data["x_train"].shape[0] > 5000

    def record(epoch: int, train_loss: float) -> None:
        row: dict[str, Any] = {"epoch": epoch, "train_loss": train_loss, "time_s": round(time.perf_counter() - t0, 2)}
        if data.get("x_val") is not None:
            v = evaluate(learner, data["x_val"], data["y_val"], want_hidden=False)
            row["val_acc"], row["val_mse"] = v["acc"], v["mse"]
        if final:
            t = evaluate(learner, data["x_test"], data["y_test"], want_hidden=True)
            row.update({"test_acc": t["acc"], "test_mse": t["mse"]})
            row.update({k: t[k] for k in t if k not in {"acc", "mse", "finite"}})
        if (not big) or epoch == epochs or diverged:
            tr = evaluate(learner, data["x_train"], data["y_train"], want_hidden=False)
            row["train_acc"], row["train_mse"] = tr["acc"], tr["mse"]
        row["diverged"] = diverged
        history.append(row)

    record(0, float("nan"))
    for epoch in range(1, epochs + 1):
        scale = task.lr_decay ** (epoch - 1)
        losses = []
        for xb, yb in loader:
            loss = learner.learn(xb, yb, scale)
            losses.append(loss)
            if not math.isfinite(loss):
                diverged = True
                break
        record(epoch, float(np.mean(losses)))
        if diverged:
            break
        if final and big:
            r = history[-1]
            print(f"{log_prefix} ep {epoch:2d} val {r.get('val_acc', float('nan')):.4f} test {r['test_acc']:.4f} "
                  f"dead {r.get('dead_ratio', float('nan')):.3f} t {r['time_s']:.0f}s", flush=True)
    return {"history": history, "diverged": diverged, "time_s": round(time.perf_counter() - t0, 2)}


def summarize_run(run: dict[str, Any], has_val: bool) -> dict[str, Any]:
    h = run["history"]
    last = h[-1]
    out: dict[str, Any] = {
        "final_test_acc": last.get("test_acc"),
        "final_train_acc": last.get("train_acc"),
        "final_zero_ratio": last.get("zero_ratio"),
        "final_dead_ratio": last.get("dead_ratio"),
        "final_act_var": last.get("act_var"),
        "epochs_run": last["epoch"],
        "diverged": run["diverged"],
        "time_s": run["time_s"],
    }
    if has_val:
        rows = [r for r in h if r["epoch"] > 0 and "val_acc" in r]
        best = max(rows, key=lambda r: (r["val_acc"], -r["epoch"])) if rows else last
        out["best_val_epoch"] = best["epoch"]
        out["best_val_acc"] = best.get("val_acc")
        out["test_acc_at_best_val"] = best.get("test_acc")
    return out


# ----------------------------------------------------------------------------- stages
def methods_for(task: TaskSpec, names: list[str] | None) -> list[MethodSpec]:
    chosen = [METHODS[n] for n in names] if names else list(METHODS.values())
    return [m for m in chosen if m.tasks is None or task.name in m.tasks]


def tune(task: TaskSpec, specs: list[MethodSpec], out: Path, data_dir: str | None, force: bool) -> dict[str, Any]:
    path = out / task.name / "tuning.json"
    record: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    if task.tune_from:
        src = json.loads((out / task.tune_from / "tuning.json").read_text())
        for spec in specs:
            if spec.name in record:
                continue
            if not spec.tune:
                record[spec.name] = {"chosen_lr": spec.lr_grid[0], "source": "fixed, not tuned"}
            elif spec.name in src:
                record[spec.name] = {"chosen_lr": src[spec.name]["chosen_lr"], "source": f"reused from {task.tune_from}"}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
        return record

    seeds = task.tune_seeds or [task.seeds[0]]
    datas = {sd: tuning_data(task, sd, data_dir) for sd in seeds}
    epochs = task.tune_epochs or task.epochs
    crit = ("mean final train acc, then train MSE, over seeds (XOR has no held-out data)" if task.dataset == "xor"
            else "mean final val acc, then val MSE, over the tuning seeds")
    for spec in specs:
        if spec.name in record and not force:
            continue
        if not spec.tune:
            record[spec.name] = {"chosen_lr": spec.lr_grid[0], "source": "fixed, not tuned"}
            continue
        evaluated: dict[float, dict[str, Any]] = {}

        def try_lr(lr: float) -> None:
            accs, mses, div, secs = [], [], False, 0.0
            for sd in seeds:
                run = train_run(spec, task, lr, sd, datas[sd], epochs=epochs, final=False)
                last = run["history"][-1]
                accs.append(last.get("val_acc") or 0.0)
                m = last.get("val_mse")
                mses.append(m if m is not None and math.isfinite(m) else float("inf"))
                div = div or run["diverged"]
                secs += run["time_s"]
            evaluated[lr] = {"lr": lr, "val_acc": float(np.mean(accs)), "val_mse": float(np.mean(mses)),
                             "val_acc_per_seed": accs, "diverged": div, "time_s": round(secs, 2)}
            print(f"[tune {task.name}] {spec.name:22s} lr={lr:<8g} val_acc={np.mean(accs):.4f} "
                  f"mse={np.mean(mses):.4g} div={div} {secs:.1f}s", flush=True)

        def key(g: dict[str, Any]) -> tuple:
            return (not g["diverged"], round(g["val_acc"], 9), -g["val_mse"])

        for lr in spec.lr_grid:
            try_lr(lr)
        extensions = 0
        while extensions < MAX_EXTENSIONS:
            best = max(evaluated.values(), key=key)["lr"]
            lo, hi = min(evaluated), max(evaluated)
            if best == hi:
                nxt = hi * GRID_STEP
            elif best == lo:
                nxt = lo / GRID_STEP
            else:
                break
            try_lr(float(f"{nxt:.6g}"))
            extensions += 1
        best = max(evaluated.values(), key=key)
        grid = [evaluated[k] for k in sorted(evaluated)]
        record[spec.name] = {
            "chosen_lr": best["lr"],
            "at_grid_edge": best["lr"] in (min(evaluated), max(evaluated)),
            "n_values_tried": len(evaluated),
            "criterion": crit,
            "tune_epochs": epochs,
            "tune_seeds": seeds,
            "grid": grid,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    return record


def final(task: TaskSpec, specs: list[MethodSpec], seeds: list[int], out: Path, data_dir: str | None,
          lr_override: dict[str, float], force: bool) -> None:
    tuning = json.loads((out / task.name / "tuning.json").read_text()) if (out / task.name / "tuning.json").exists() else {}
    runs_dir = out / task.name / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        if spec.name in lr_override:
            lr, src = lr_override[spec.name], "command-line override"
        elif spec.name in tuning:
            lr, src = tuning[spec.name]["chosen_lr"], "tuning.json"
        else:
            print(f"[final {task.name}] skip {spec.name}: no tuned lr (run --stage tune or pass --lr)", flush=True)
            continue
        for seed in seeds:
            jpath = runs_dir / f"{spec.name}_seed{seed}.json"
            if jpath.exists() and not force:
                prev = json.loads(jpath.read_text())
                if prev.get("lr") == lr:
                    continue
            data = load_data(task, seed, data_dir)
            run = train_run(spec, task, lr, seed, data, epochs=task.epochs, final=True,
                            log_prefix=f"[{task.name} {spec.name} s{seed}]")
            has_val = data.get("x_val") is not None
            summ = summarize_run(run, has_val)
            payload = {"task": task.name, "method": spec.name, "label": spec.label, "seed": seed, "lr": lr,
                       "lr_source": src, "dims": task.dims, "epochs": task.epochs, "batch_size": task.batch_size,
                       "lr_decay": task.lr_decay, "threads": torch.get_num_threads(), **summ}
            jpath.write_text(json.dumps(payload, indent=2))
            cols = sorted({k for r in run["history"] for k in r})
            with (runs_dir / f"{spec.name}_seed{seed}.csv").open("w") as f:
                f.write(",".join(cols) + "\n")
                for r in run["history"]:
                    f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")
            print(f"[final {task.name}] {spec.name:22s} seed={seed:<3d} lr={lr:<8g} test={summ['final_test_acc']:.4f} "
                  f"best-val-test={summ.get('test_acc_at_best_val') or float('nan'):.4f} "
                  f"dead={summ['final_dead_ratio'] if summ['final_dead_ratio'] is not None else float('nan'):.3f} "
                  f"div={summ['diverged']} {summ['time_s']:.1f}s", flush=True)


# ----------------------------------------------------------------------------- summary
def _fmt(vals: list[float], pct: bool = True) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    k = 100.0 if pct else 1.0
    m, s = k * float(np.mean(vals)), k * float(np.std(vals))
    return f"{m:.2f} ± {s:.2f}" if len(vals) > 1 else f"{m:.2f}"


def summarize(out: Path) -> str:
    lines = ["# Same-scale baselines: BP vs PCN vs 3Q", "",
             "Generated by `threeq_clean/experiments/run_baselines.py --summarize`; hand-written findings, if any, "
             "come from `findings.md` in this folder.", ""]
    findings = out / "findings.md"
    if findings.exists():
        lines += [findings.read_text().strip(), ""]
    lines += [
        "## Setup", "",
        "- Same layer sizes, data split, epochs, batch size, batch order (DataLoader shuffled with the run seed, "
        "as `train.py` does), epoch lr decay and seeds for every method on a task.",
        "- **BP (SGD, MSE)**: ReLU MLP, linear readout, no bias (bias in `*_bias` tasks), plain SGD on "
        "1/2·Σ(ŷ−y)², explicit backward pass checked against autograd.",
        "- **PCN** (Whittington & Bogacz 2017, the form of `pcn/PCN.py` and `pcn/legacy/PCN_nonlinear.py`): "
        "μ_{l+1} = W_l φ(x_l), F = ½Σ‖x_l − μ_l‖²; training clamps input and target, starts hidden nodes at the "
        "feedforward sweep, relaxes 20 steps with x_lr 0.1, then ΔW_l = lr·mean(e_{l+1} φ(x_l)ᵀ). Prediction is the "
        "feedforward sweep, which is the exact free-output equilibrium. φ = identity (linear), ReLU (same as 3Q/BP) "
        "or tanh (team's legacy choice, toy tasks only). Input is not passed through φ.",
        "- **3Q**: `ThreeQNetwork` with the committed config of each task (`run_xor.py`, `run_two_moons.py`, "
        "`run_mnist.py`, `run_jepa_experiments.py` Exp 3); linear 3Q sets hidden and output activation to identity. "
        "deep_moons uses the healthy shallow-moons config at 2-16-8-2; the committed collapse config is its own row.",
        "- **BP (Adam, CE, bias)**: reference row only (different loss, optimizer and biases), the form of the "
        "official PDM BP baseline.",
        "- **Learning rate**: picked on held-out data only, same rule for every method: 4-value grid (×3 spacing; "
        "3Q's grid multiplies the committed lr_ff and lr_fb together), plus up to 2 extra values beyond an edge "
        "if the best sits there. XOR has no held-out data, so it uses training accuracy. Moons tasks use a 75/25 "
        "split of each seed's training set and average over the 3 seeds; MNIST uses the official 10k validation "
        "split with 3-epoch runs at seed 0; mnist_deep reuses MNIST's choice.",
        "- Accuracies in %, mean ± std over seeds (population std). *dead hidden* = share of hidden units that are "
        "zero on every test sample, *zero act* = share of zero activations (ReLU models only).",
        "",
        "Reproduce (repo root, CPU):",
        "",
        "```bash",
        ".venv/bin/python -m pytest threeq_clean/tests/test_baselines.py",
        ".venv/bin/python threeq_clean/experiments/run_baselines.py --tasks xor moons deep_moons xor_bias moons_bias deep_moons_bias --threads 1",
        ".venv/bin/python threeq_clean/experiments/run_baselines.py --tasks mnist --threads 4",
        ".venv/bin/python threeq_clean/experiments/run_baselines.py --tasks mnist_deep --threads 4",
        "# add a method later: a module that calls threeq_clean.baselines.register_method, then",
        ".venv/bin/python threeq_clean/experiments/run_baselines.py --tasks mnist --methods <name> --plugin <module>",
        "```",
        "",
    ]
    order = list(METHODS)
    for task_name in TASKS:
        tdir = out / task_name
        runs = sorted((tdir / "runs").glob("*.json")) if (tdir / "runs").exists() else []
        if not runs:
            continue
        task = TASKS[task_name]
        tuning = json.loads((tdir / "tuning.json").read_text()) if (tdir / "tuning.json").exists() else {}
        by_m: dict[str, list[dict[str, Any]]] = {}
        for p in runs:
            r = json.loads(p.read_text())
            by_m.setdefault(r["method"], []).append(r)
        has_val = any("test_acc_at_best_val" in r for rs in by_m.values() for r in rs)
        lines += [f"## {task_name} ({'-'.join(map(str, task.dims))}, {task.epochs} epochs, batch {task.batch_size}"
                  f"{', lr decay ' + str(task.lr_decay) if task.lr_decay != 1.0 else ''})", ""]
        hdr = "| method | lr | seeds | final test acc | " + ("test acc @ best val | " if has_val else "") + \
              "final train acc | dead hidden | zero act | diverged | s/run |"
        lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
        for name in sorted(by_m, key=lambda n: order.index(n) if n in order else 99):
            rs = sorted(by_m[name], key=lambda r: r["seed"])
            t = tuning.get(name, {})
            lr_txt = f"{rs[0]['lr']:g}" + (" (edge)" if t.get("at_grid_edge") else "")
            linear = METHODS[name].linear if name in METHODS else False
            relu_like = not linear and "tanh" not in name
            cells = [rs[0]["label"], lr_txt, ",".join(str(r["seed"]) for r in rs),
                     _fmt([r["final_test_acc"] for r in rs])]
            if has_val:
                cells.append(_fmt([r.get("test_acc_at_best_val") for r in rs]))
            cells += [_fmt([r["final_train_acc"] for r in rs]),
                      _fmt([r["final_dead_ratio"] for r in rs]) if relu_like else "–",
                      _fmt([r["final_zero_ratio"] for r in rs]) if relu_like else "–",
                      str(sum(bool(r["diverged"]) for r in rs)),
                      f"{np.mean([r['time_s'] for r in rs]):.0f}"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        if tuning:
            lines.append("Learning-rate selection (" + next((v.get("criterion") for v in tuning.values() if v.get("criterion")), "see tuning.json") + "):")
            lines.append("")
            for name in sorted(tuning, key=lambda n: order.index(n) if n in order else 99):
                v = tuning[name]
                if "grid" in v:
                    g = ", ".join(f"{e['lr']:g}→{100 * (e['val_acc'] or 0):.1f}{'(div)' if e['diverged'] else ''}" for e in v["grid"])
                    lines.append(f"- {name}: {g}; chose {v['chosen_lr']:g}"
                                 + (" (still at the edge after extending)" if v.get("at_grid_edge") else ""))
                else:
                    lines.append(f"- {name}: {v['chosen_lr']:g} ({v.get('source', '')})")
            lines.append("")
    text = "\n".join(lines)
    (out / "summary.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=[], choices=list(TASKS))
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    ap.add_argument("--lr", nargs="*", default=[], help="method=value overrides, skip tuning for that method")
    ap.add_argument("--plugin", nargs="*", default=[], help="modules that call register_method")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    for mod in args.plugin:
        importlib.import_module(mod)
    out = Path(args.out_dir)
    overrides = {k: float(v) for k, v in (s.split("=", 1) for s in args.lr)}
    for name in args.tasks:
        task = TASKS[name]
        specs = methods_for(task, args.methods)
        t0 = time.perf_counter()
        if args.stage in ("tune", "all"):
            tune(task, [s for s in specs if s.name not in overrides], out, args.data_dir, args.force)
        if args.stage in ("final", "all"):
            final(task, specs, args.seeds or task.seeds, out, args.data_dir, overrides, args.force)
        print(f"[{name}] done in {time.perf_counter() - t0:.0f}s (threads={args.threads})", flush=True)
    if args.summarize or args.tasks:
        summarize(out)


if __name__ == "__main__":
    main()
