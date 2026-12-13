"""Compare the user's 3Q (threeq/ThreeQ_predictive_demo.py) with threeq_clean and the
official PDM implementation (PredictiveErrorPropagationFullClampNoFreePhase).

Sub-commands (run from the repo root with .venv/bin/python):
  check   float64 numeric check: same initial weights, same MNIST batches, a few learning
          steps; drift of the demo from PDM and from threeq_clean, with the demo's opt-in
          parity switches turned on cumulatively and left out one at a time.
  run     MNIST accuracy runs through the demo CLI (`--dataset mnist`), several processes in
          parallel; finished runs are skipped.
  tables  print the accuracy tables from threeq/results/mnist_compare/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path("threeq/results/mnist_compare")  # repo-relative on purpose
PDM_SRC = REPO / "third_party/PDM/contrastive_pdm/src"

# ----------------------------------------------------------------------------------------
# Parity switches of the demo. Each entry flips ONE difference to the PDM behaviour.
# ----------------------------------------------------------------------------------------
FLAGS = {
    # name: (constructor kwargs, CLI args, short description)
    "schedule": (
        dict(x_lr_rule="divide_by_slow_loop_index"),
        ["--x_lr_rule", "divide_by_slow_loop_index"],
        "neural step 0.6 decays as 0.6/(0.01 t + 1) instead of constant 0.6",
    ),
    "no_eb_gate": (
        dict(is_eb_gated_by_u_in_increment=False),
        ["--no_eb_gate"],
        "backward error not multiplied by gate(x) in the increment update",
    ),
    "sequential": (
        dict(update_xs_scheme="one_by_one"),
        ["--update_xs_scheme", "one_by_one"],
        "Gauss-Seidel (layer by layer) instead of synchronous relaxation",
    ),
    "reset": (
        dict(reset_before_learn=True),
        ["--reset_before_learn"],
        "clamped relaxation starts from zero instead of the free-phase state",
    ),
    "refresh": (
        dict(refresh_vs_before_update_ws=True),
        ["--refresh_vs"],
        "weight update uses v_f / v_b of the final state, not the previous step",
    ),
    "no_post_gate": (
        dict(is_post_gated_by_post_x=False),
        ["--no_post_gate"],
        "no f'(x) gating of the post-synaptic error (official best: no gating)",
    ),
    "output_relu": (
        dict(is_output_x_gated_by_u=True),
        ["--output_relu"],
        "ReLU on the output layer during free inference",
    ),
    "lr_ff_fb": (
        dict(mean_dw=True, ws_lr_ff=0.005, ws_lr_fb=0.001),
        ["--mean_dw", "--ws_lr_ff", "0.005", "--ws_lr_fb", "0.001", "--ws_lr", "0.005"],
        "separate lr_ff 0.005 / lr_fb 0.001 (batch mean) instead of one shared lr",
    ),
    "no_wb0": (
        dict(update_input_feedback=False),
        ["--no_input_feedback_update"],
        "W_b(0) is never updated",
    ),
    "xavier": (
        dict(weight_init="xavier_uniform"),
        ["--weight_init", "xavier_uniform"],
        "Xavier-uniform initialisation instead of nn.Linear's default",
    ),
}
# Order used for the cumulative table (cosmetic ones last).
CUMULATIVE_ORDER = [
    "schedule", "no_eb_gate", "sequential", "reset", "refresh",
    "no_post_gate", "output_relu", "lr_ff_fb", "no_wb0",
]


def _import_demo():
    sys.path.insert(0, str(REPO / "threeq"))
    import ThreeQ_predictive_demo as demo  # noqa: E402

    return demo


# ----------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------
def _demo_kwargs(flag_names):
    kw = dict(
        vf_coeff=0.5,
        num_inference_iterations=20,
        update_u_with="increment",
        increment_when_update_u_with_increment=0.6,
        update_xs_scheme="all_at_once",
        ws_lr=0.005 / 20,  # the demo's batch-sum rate equivalent to lr_ff 0.005 at batch 20
    )
    for name in flag_names:
        if name == "xavier":
            continue  # weights are copied from PDM in the numeric check
        kw.update(FLAGS[name][0])
    return kw


def cmd_check(args):
    sys.path.insert(0, str(PDM_SRC))
    sys.path.insert(0, str(REPO))
    from activations import relu as pdm_relu  # noqa: E402
    from PredictiveErrorPropagationFullClampNoFreePhase import (  # noqa: E402
        PredictiveErrorPropagationFullClampNoFreePhase as PDM,
    )
    from threeq_clean.model import ThreeQNetwork  # noqa: E402

    demo = _import_demo()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)

    train_ds, _, test_ds, *_ = demo.build_mnist_datasets()
    xs_all = train_ds.tensors[0][: args.steps * 20].double()
    ys_all = train_ds.tensors[1][: args.steps * 20].double()
    x_eval = test_ds.tensors[0][:200].double()

    def run(arch, demo_flags, use_gating=False, clean_kw=None, extra_demo_kw=None):
        n_conn = len(arch) - 1
        torch.manual_seed(0)
        off = PDM(arch, 0.5, 0.5, activation=pdm_relu, device=torch.device("cpu"), use_gating=use_gating)
        for l in range(n_conn):
            off.Wff[l]["weight"] = off.Wff[l]["weight"].double()
            off.Wfb[l]["weight"] = off.Wfb[l]["weight"].double()
        lr = {"ff": np.array([5e-3] * n_conn), "fb": np.array([1e-3] * n_conn)}

        dm = demo.ThreeQPredictiveDemo(
            arch, batch_size=20, device="cpu", seed=0, **{**_demo_kwargs(demo_flags), **(extra_demo_kw or {})}
        )
        clean_args = dict(
            dims=arch, lr_ff=[5e-3] * n_conn, lr_fb=[1e-3] * n_conn, gamma_f=0.5, gamma_b=0.5,
            update_u_with="increment", update_scheme="sequential", x_lr=0.6, x_lr_stop=0.02,
            x_lr_rule="divide_by_slow_loop_index", x_lr_decay_multiplier=0.01, num_inference_steps=20,
            activation="relu", output_activation="relu", use_gating=use_gating,
            update_input_feedback=True,
        )
        clean_args.update(clean_kw or {})
        clean = ThreeQNetwork(**clean_args).double()
        with torch.no_grad():
            for l in range(n_conn):
                for net in (dm, clean):
                    net.forward_layers[l].weight.copy_(off.Wff[l]["weight"])
                    net.backward_layers[l].weight.copy_(off.Wfb[l]["weight"])
        w0 = [off.Wff[l]["weight"].clone() for l in range(n_conn)] + [off.Wfb[l]["weight"].clone() for l in range(1, n_conn)]

        for s in range(args.steps):
            x, y = xs_all[s * 20 : (s + 1) * 20], ys_all[s * 20 : (s + 1) * 20]
            off.batch_step_hopfield(x.T, y.T, lr, 0.6, 0.02, "divide_by_slow_loop_index", 0.01, 20)
            clean.learn(x, y)
            dm.predict(x)  # the demo's training loop always predicts right before learning
            dm.learn(x, y)

        def wdiff(net, ref_ff, ref_fb):
            dff = max((net.forward_layers[l].weight - ref_ff[l]).abs().max().item() for l in range(n_conn))
            dfb = max((net.backward_layers[l].weight - ref_fb[l]).abs().max().item() for l in range(1, n_conn))
            return max(dff, dfb)

        off_ff = [off.Wff[l]["weight"] for l in range(n_conn)]
        off_fb = [off.Wfb[l]["weight"] for l in range(n_conn)]
        moved = min(
            (a - b).abs().max().item()
            for a, b in zip(off_ff + off_fb[1:], w0)
        )
        neurons = [n.double() for n in off.init_neurons(x_eval.size(0), device=torch.device("cpu"))]
        off_out = off.run_neural_dynamics(
            x_eval.T, 0, neurons, 0.6, 0.02, "divide_by_slow_loop_index", 0.01, 20, output_clamp=False
        )[-1].T
        dm_out = dm.predict(x_eval)
        clean_out = clean.predict(x_eval)
        argmax_agree = float((dm_out.argmax(1) == off_out.argmax(1)).double().mean())
        return {
            "dW_vs_pdm": wdiff(dm, off_ff, off_fb),
            "dOut_vs_pdm": (dm_out - off_out).abs().max().item(),
            "argmax_agree_vs_pdm": argmax_agree,
            "dW_vs_clean": wdiff(dm, [c.weight for c in clean.forward_layers], [c.weight for c in clean.backward_layers]),
            "dWb0_vs_clean": (dm.backward_layers[0].weight - clean.backward_layers[0].weight).abs().max().item(),
            "dOut_vs_clean": (dm_out - clean_out).abs().max().item(),
            "clean_vs_pdm": max(
                wdiff(clean, off_ff, off_fb), (clean_out - off_out).abs().max().item()
            ),
            "min_movement": moved,
        }

    all_flags = list(CUMULATIVE_ORDER)
    report = {"steps": args.steps, "archs": {}}
    for arch in ([784, 500, 10], [784, 500, 256, 10]):
        key = "-".join(map(str, arch))
        rows = []
        print(f"\n=== {key}: {args.steps} batches of 20 MNIST training images, float64 ===")
        hdr = f"{'config':<38}{'dW vs PDM':>11}{'dOut vs PDM':>13}{'argmax=PDM':>12}{'dW vs clean':>13}{'dOut vs clean':>15}"
        print(hdr)

        def show(name, r):
            print(f"{name:<38}{r['dW_vs_pdm']:>11.2e}{r['dOut_vs_pdm']:>13.2e}{r['argmax_agree_vs_pdm']:>12.3f}"
                  f"{r['dW_vs_clean']:>13.2e}{r['dOut_vs_clean']:>15.2e}")
            rows.append({"config": name, **r})

        show("as-is (no parity switch)", run(arch, []))
        on = []
        for f in CUMULATIVE_ORDER:
            on.append(f)
            show(f"+ {f}", run(arch, on))
        for f in CUMULATIVE_ORDER:
            show(f"all but {f}", run(arch, [g for g in all_flags if g != f]))
        # batch-sum with lr/B (the demo's own convention) vs batch-mean: a pure lr rescaling
        show("all, but batch-sum with lr_ff/20, lr_fb/20",
             run(arch, all_flags, extra_demo_kw=dict(mean_dw=False, ws_lr_ff=0.005 / 20, ws_lr_fb=0.001 / 20)))
        # synchronous demo vs clean synchronous
        show("all but sequential vs clean(sync)",
             run(arch, [g for g in all_flags if g != "sequential"], clean_kw={"update_scheme": "synchronous"}))
        # gating parity: PDM use_gating=True also gates the output layer
        gate_flags = [g for g in all_flags if g != "no_post_gate"]
        show("gating on (PDM gating), output ungated", run(arch, gate_flags, use_gating=True))
        show("gating on + gate_output_post", run(arch, gate_flags, use_gating=True,
                                                 extra_demo_kw=dict(is_output_post_gated_by_post_x=True)))
        # W_b(0): clean also updates it by default; compare with demo's update (mean, lr_fb)
        r_wb0 = run(arch, [g for g in all_flags if g != "no_wb0"])
        print(f"W_b(0) demo vs clean (both update it): max diff {r_wb0['dWb0_vs_clean']:.2e}")
        print(f"clean vs PDM (reference): {rows[0]['clean_vs_pdm']:.2e}; min weight movement {rows[0]['min_movement']:.2e}")
        report["archs"][key] = {"rows": rows, "wb0_demo_vs_clean": r_wb0["dWb0_vs_clean"]}

    out = RESULTS / "numeric_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out}")


# ----------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------
ARCHS = {"mnist": ([784, 500, 10], 15), "mnist_deep": ([784, 500, 256, 10], 12)}
PARITY_ALL = [f for f in FLAGS]  # every switch, incl. xavier init


def config_cli(flag_names, overrides=None):
    cli = ["--x_lr", "0.6", "--ws_lr_decay", "0.95"]
    for f in flag_names:
        cli += FLAGS[f][1]
    if overrides:
        cli += overrides
    return cli


CKPT_ROOT = Path("data/threeq_mnist_compare_ckpt")  # gitignored
DEEP_TUNE_GRID = [2.5e-5, 7.5e-5, 7.5e-4, 2.5e-3]  # as-is ws_lr is 2.5e-4; x0.1, x0.3, x3, x10


def build_jobs(groups, seeds, archs, tuned_ws_lr=None):
    jobs = []
    for group in groups:
        for task in archs:
            dims, epochs = ARCHS[task]
            ep = epochs
            if group == "as_is":
                configs = {"as_is": config_cli([])}
            elif group == "parity":
                configs = {"parity_all": config_cli(PARITY_ALL)}
            elif group == "add_one":
                configs = {f"as_is+{f}": config_cli([f]) for f in FLAGS if f not in ("no_wb0",)}
            elif group == "leave_one":
                configs = {
                    f"parity-{f}": config_cli([g for g in PARITY_ALL if g != f])
                    for f in FLAGS if f not in ("no_wb0",)
                }
            elif group == "as_is_x01":
                configs = {"as_is_x_lr0.1": config_cli([], ["--x_lr", "0.1"])}
            elif group == "deep_tune":
                ep = 3
                configs = {f"tune_as_is_ws_lr{v:g}": config_cli([], ["--ws_lr", repr(v)]) for v in DEEP_TUNE_GRID}
            elif group == "deep_tuned":
                configs = {f"as_is_tuned_ws_lr{tuned_ws_lr:g}": config_cli([], ["--ws_lr", repr(tuned_ws_lr)])}
            elif group == "combo":
                # Attribution check: switch the three demo choices the single-flag ablations
                # point at back on together, starting from full parity.
                combos = [("no_post_gate", "xavier"), ("no_post_gate", "xavier", "no_eb_gate")]
                configs = {
                    "parity-" + "-".join(c): config_cli([g for g in PARITY_ALL if g not in c]) for c in combos
                }
            elif group == "deep_diag":
                # Diagnostic for the deep as-is failure: one parity switch at a time, 3 epochs.
                ep = 3
                configs = {f"diag3ep_as_is+{f}": config_cli([f]) for f in FLAGS if f not in ("no_wb0",)}
            elif group == "sanity":
                ep = 2
                configs = {"sanity_shuffled_labels_as_is": config_cli([], ["--shuffle_train_labels"])}
            else:
                raise ValueError(group)
            for name, cli in configs.items():
                for seed in seeds:
                    out_dir = RESULTS / task / name / f"seed{seed}"
                    cmd = [
                        str(REPO / ".venv/bin/python"), "threeq/ThreeQ_predictive_demo.py",
                        "--dataset", "mnist", "--device", "cpu", "--seed", str(seed),
                        "--dims", *map(str, dims), "--epochs", str(ep),
                        "--mnist_data_dir", "data", "--out_dir", str(out_dir),
                        "--save_model", str(CKPT_ROOT / task / name / f"seed{seed}.pt"), *cli,
                    ]
                    jobs.append((out_dir, cmd))
    return jobs


def cmd_run(args):
    jobs = build_jobs(args.groups, args.seeds, args.tasks, args.tuned_ws_lr)
    todo = [(o, c) for o, c in jobs if not (REPO / o / "summary.json").exists()]
    print(f"{len(jobs)} runs, {len(todo)} to do, {args.workers} workers x {args.threads} threads")
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), TQDM_DISABLE="1")

    def one(job):
        out_dir, cmd = job
        (REPO / out_dir).mkdir(parents=True, exist_ok=True)
        with open(REPO / out_dir / "log.txt", "w") as log:
            rc = subprocess.call(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"[{'ok' if rc == 0 else f'rc={rc}'}] {out_dir}", flush=True)
        return rc

    with ThreadPoolExecutor(args.workers) as pool:
        rcs = list(pool.map(one, todo))
    print(f"done: {sum(r == 0 for r in rcs)}/{len(rcs)} ok")


# ----------------------------------------------------------------------------------------
# artifact: is the as-is test accuracy an evaluation artefact?
# ----------------------------------------------------------------------------------------
def _load_trained(demo, task, name, seed):
    run_dir = REPO / RESULTS / task / name / f"seed{seed}"
    summ = json.loads((run_dir / "summary.json").read_text())
    ns = argparse.Namespace(**summ["config"])
    sd = torch.load(REPO / CKPT_ROOT / task / name / f"seed{seed}.pt", map_location="cpu")

    def fresh():
        m = demo.build_model_from_args(ns, "cpu", task_type="classification")
        m.load_state_dict(sd)
        return m

    return fresh, summ, sd


def _state_fingerprint(model):
    return float(sum(p.double().abs().sum() for p in model.state_dict().values()))


def cmd_artifact(args):
    torch.set_num_threads(args.threads)
    demo = _import_demo()
    fresh, summ, sd = _load_trained(demo, args.task, args.name, args.seed)
    _, _, test_ds, *_ = demo.build_mnist_datasets(str(REPO / "data"))
    X, Y = test_ds.tensors
    y = Y.argmax(1)
    n = X.size(0)
    out = {"run": f"{args.task}/{args.name}/seed{args.seed}", "summary_final_test_acc": summ["final_test_acc"]}

    def preds(model, bs, order=None, before_batch=None):
        idx = torch.arange(n) if order is None else order
        P = torch.empty(n, Y.size(1))
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            if before_batch is not None:
                model = before_batch(model, b)
            P[b] = model.predict(X[b])
        return P

    def acc(P):
        return float((P.argmax(1) == y).float().mean())

    # 0. The harness's own evaluate() on the reloaded final checkpoint; must equal summary.json.
    model = fresh()
    fp0 = _state_fingerprint(model)

    def no_learn(*a, **k):
        raise RuntimeError("learn() was called during evaluation")

    model.learn = no_learn  # any clamp of the output during evaluation would go through learn()
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1000, shuffle=False)
    out["evaluate_bs1000"] = demo.evaluate(loader, model, task_type="classification")["accuracy"]
    out["weights_unchanged_by_eval"] = _state_fingerprint(model) == fp0
    out["learn_never_called_in_eval"] = True  # no_learn would have raised

    # 1. Label-free predictions (only images go in), scored afterwards.
    P_ref = preds(fresh(), 1000)
    out["label_free_bs1000"] = acc(P_ref)

    def compare(tag, P):
        out[tag] = {
            "acc": acc(P),
            "argmax_agree_with_ref": float((P.argmax(1) == P_ref.argmax(1)).float().mean()),
            "max_abs_output_diff": float((P - P_ref).abs().max()),
        }

    # 2. A brand-new model (fresh state, weights reloaded) for every test batch.
    compare("fresh_model_per_batch_bs1000", preds(fresh(), 1000, before_batch=lambda m, b: fresh()))
    # 3. Test set in reverse order.
    compare("reversed_order_bs1000", preds(fresh(), 1000, order=torch.arange(n - 1, -1, -1)))
    # 4. Random order, different batch sizes.
    g = torch.Generator().manual_seed(123)
    compare("random_order_bs1000", preds(fresh(), 1000, order=torch.randperm(n, generator=g)))
    compare("bs20", preds(fresh(), 20))
    compare("bs1", preds(fresh(), 1))

    # 5. Garbage in every state tensor (x, u, v_f, v_b, e_f, e_b) before each batch.
    def garbage(m, b):
        m._ensure_capacity(len(b))
        for buf in (m.xs, m.us, m.vfs, m.vbs, m.efs, m.ebs):
            for t in buf:
                t.copy_(torch.randn_like(t) * 10)
        return m

    compare("garbage_state_before_each_batch", preds(fresh(), 1000, before_batch=garbage))

    # 6. Worst case for a leak: before predicting each test batch, run learn() on that same
    # batch with its TRUE labels clamped, then put the trained weights back (state stays).
    # If anything from learn() survived into predict(), accuracy would jump towards 100%.
    def learn_on_test_labels(m, b):
        m.learn(X[b], Y[b])
        m.load_state_dict(sd)
        return m

    compare("learn_on_true_test_labels_then_predict", preds(fresh(), 1000, before_batch=learn_on_test_labels))

    # Positive control: the same, but with predict()'s state reset disabled, i.e. a harness
    # that WOULD leak. Shows the check above is able to see a leak.
    def leaky(m, b):
        m.reset_us_xs = lambda: None
        return learn_on_test_labels(m, b)

    compare("positive_control_leaky_predict_no_reset", preds(fresh(), 1000, before_batch=leaky))

    path = REPO / RESULTS / f"artifact_check_{args.task}_{args.name}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"wrote {os.path.relpath(path, REPO)}")


# ----------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------
def _ms(vals):
    vals = [100 * v for v in vals]
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}"


def cmd_tables(args):
    root = REPO / RESULTS
    for task in ARCHS:
        tdir = root / task
        if not tdir.exists():
            continue
        dims, epochs = ARCHS[task]
        print(f"\n### {task} ({'-'.join(map(str, dims))}, {epochs} epochs)\n")
        print("| config | seeds | final test % | test % at best val | best val epoch | final val % | peak test % | sec/run |")
        print("|---|---|---|---|---|---|---|---|")
        for cdir in sorted(p for p in tdir.iterdir() if p.is_dir()):
            sums = [json.loads(p.read_text()) for p in sorted(cdir.glob("seed*/summary.json"))]
            if not sums:
                continue
            seeds = ",".join(str(s["seed"]) for s in sums)
            print(
                f"| {cdir.name} | {seeds} | {_ms([s['final_test_acc'] for s in sums])} | "
                f"{_ms([s['test_acc_at_best_val'] for s in sums])} | "
                f"{'/'.join(str(s['best_val_epoch']) for s in sums)} | {_ms([s['final_val_acc'] for s in sums])} | "
                f"{_ms([s['peak_test_acc'] for s in sums])} | {np.mean([s['total_sec'] for s in sums]):.0f} |"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--steps", type=int, default=5)
    c.add_argument("--threads", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--groups", nargs="+", default=["as_is", "parity"],
                   choices=["as_is", "parity", "add_one", "leave_one", "as_is_x01", "deep_tune", "deep_tuned", "deep_diag", "combo", "sanity"])
    r.add_argument("--tuned_ws_lr", type=float, default=None)
    r.add_argument("--tasks", nargs="+", default=list(ARCHS), choices=list(ARCHS))
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--threads", type=int, default=2)
    sub.add_parser("tables")
    a = sub.add_parser("artifact")
    a.add_argument("--task", default="mnist", choices=list(ARCHS))
    a.add_argument("--name", default="as_is")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    {"check": cmd_check, "run": cmd_run, "tables": cmd_tables, "artifact": cmd_artifact}[args.cmd](args)


if __name__ == "__main__":
    os.chdir(REPO)
    main()
