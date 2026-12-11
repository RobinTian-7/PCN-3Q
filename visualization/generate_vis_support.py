import json
import sys
from pathlib import Path

import numpy as np
import torch

# PCN 模型代码在仓库的 pcn/ 目录
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pcn"))
from PCN import PCN, build_california_housing_datasets, build_linear_datasets


def build_dataset(args):
    if args.dataset == "linear":
        train_ds, _, in_dim, out_dim = build_linear_datasets(
            train_size=args.train_size,
            test_size=args.test_size,
            seed=args.seed,
            input_dim=args.input_dim,
            output_dim=args.output_dim,
            noise_std=args.noise_std,
        )
        hid = args.dims[1:-1] if len(args.dims) > 2 else [max(4, in_dim * 2)]
        dims = [in_dim, *hid, out_dim]
        xs_all = train_ds.tensors[0].numpy()
        ys_all = train_ds.tensors[1].numpy()
        description = f"Dataset: linear | dims={dims}"
    elif args.dataset == "housing":
        train_ds, _, in_dim, out_dim = build_california_housing_datasets(
            train_size=args.train_size,
            test_size=args.test_size,
            seed=args.seed,
            data_home=args.housing_data_home,
        )
        hid = args.dims[1:-1] if len(args.dims) > 2 else [max(16, in_dim * 2)]
        dims = [in_dim, *hid, out_dim]
        xs_all = train_ds.tensors[0].numpy()
        ys_all = train_ds.tensors[1].numpy()
        description = f"Dataset: california_housing | dims={dims}"
    else:
        dims = args.dims
        rng = np.random.default_rng(args.seed)
        n_pts = max(args.rounds, args.samples) * args.batch_size + 1
        xs_all = rng.uniform(-1.5, 1.5, (n_pts, dims[0])).astype(np.float32)
        ys_all = xs_all.sum(axis=1, keepdims=True).astype(np.float32)
        description = f"Dataset: inline (y=Σxᵢ) | dims={dims}"

    return dims, xs_all, ys_all, description


def build_model(args, dims):
    return PCN(
        dims=dims,
        batch_size=args.batch_size,
        x_lr=args.x_lr,
        w_lr=args.w_lr,
        num_inference_iterations=args.iters,
        seed=args.seed,
    )


def _reduce_batch_tensor(tensor, sample_mode):
    if sample_mode == "mean" and tensor.shape[0] > 1:
        return tensor.mean(0)
    return tensor[0]


def _collect_display_state(model, sample_mode):
    xs = []
    vs = []
    for layer in range(model.num_layers):
        xs.append(_reduce_batch_tensor(model.xs[layer], sample_mode).detach().cpu().tolist())
        vs.append(_reduce_batch_tensor(model.vs[layer], sample_mode).detach().cpu().tolist())
    return xs, vs


def _compute_display_metrics(xs, vs):
    total_error = 0.0
    energy = 0.0
    for layer in range(1, len(xs)):
        diff = np.asarray(xs[layer], dtype=np.float64) - np.asarray(vs[layer], dtype=np.float64)
        total_error += float(np.abs(diff).sum())
        energy += float(np.mean(diff ** 2))
    return total_error, energy


def _compute_batch_metrics(model):
    total_error = float(
        sum((model.xs[layer] - model.vs[layer]).abs().sum().item() for layer in range(1, model.num_layers))
    )
    energy = float(
        sum(((model.xs[layer] - model.vs[layer]) ** 2).mean().item() for layer in range(1, model.num_layers))
    )
    return total_error, energy


def take_snapshot(model, *, step, phase, inf_iter, sample_mode):
    xs, vs = _collect_display_state(model, sample_mode)
    total_error, energy = _compute_display_metrics(xs, vs)
    batch_total_error, batch_energy = _compute_batch_metrics(model)
    weights = [layer.weight.detach().cpu().tolist() for layer in model.forward_layers]
    return {
        "step": step,
        "phase": phase,
        "inf_iter": inf_iter,
        "batch_size": model.batch_size,
        "xs": xs,
        "vs": vs,
        "weights": weights,
        "total_error": total_error,
        "energy": energy,
        "batch_total_error": batch_total_error,
        "batch_energy": batch_energy,
    }


def _setup_predict(model, x_t, warm_start):
    model._ensure_capacity(x_t.shape[0])
    if not warm_start:
        model.reset_xs()
    model.xs[0].copy_(x_t)
    model.update_vs()


def _run_phase_updates(model, *, args, update_xs_kwargs):
    prev_energy = _compute_batch_metrics(model)[1]
    stale_iters = 0
    used_iters = 0

    for inf_iter in range(1, args.iters + 1):
        model.update_xs(**update_xs_kwargs)
        model.update_vs()
        used_iters = inf_iter

        current_energy = _compute_batch_metrics(model)[1]
        if (
            args.energy_early_stop_patience > 0
            and abs(current_energy - prev_energy) < args.energy_early_stop_tol
        ):
            stale_iters += 1
        else:
            stale_iters = 0
        prev_energy = current_energy

        yield inf_iter

        if args.energy_early_stop_patience > 0 and stale_iters >= args.energy_early_stop_patience:
            break

    return used_iters


def _record_predict_phase(model, snapshots, args, *, step, x_t):
    _setup_predict(model, x_t, args.warm_start)
    used_iters = 0

    if args.granularity == "inference":
        snapshots.append(
            take_snapshot(model, step=step, phase="predict_init", inf_iter=0, sample_mode=args.sample)
        )
        for inf_iter in _run_phase_updates(
            model,
            args=args,
            update_xs_kwargs=dict(is_include_input_layer=False, is_include_last_layer=True),
        ):
            used_iters = inf_iter
            snapshots.append(
                take_snapshot(
                    model,
                    step=step,
                    phase="predict_infer",
                    inf_iter=inf_iter,
                    sample_mode=args.sample,
                )
            )
    else:
        for inf_iter in _run_phase_updates(
            model,
            args=args,
            update_xs_kwargs=dict(is_include_input_layer=False, is_include_last_layer=True),
        ):
            used_iters = inf_iter
        snapshots.append(
            take_snapshot(model, step=step, phase="predict_done", inf_iter=used_iters, sample_mode=args.sample)
        )

    model.init_forward()
    snapshots.append(
        take_snapshot(model, step=step, phase="predict_commit", inf_iter=used_iters, sample_mode=args.sample)
    )


def _setup_learn(model, x_t, y_t, warm_start):
    model._ensure_capacity(x_t.shape[0])
    if not warm_start:
        model.reset_xs()
    model.xs[0].copy_(x_t)
    model.init_forward()
    model.xs[-1].copy_(y_t)
    model.update_vs()


def _record_learn_phase(model, snapshots, args, *, step, x_t, y_t):
    _setup_learn(model, x_t, y_t, args.warm_start)
    used_iters = 0

    if args.granularity == "inference":
        snapshots.append(
            take_snapshot(model, step=step, phase="learn_init", inf_iter=0, sample_mode=args.sample)
        )
        for inf_iter in _run_phase_updates(
            model,
            args=args,
            update_xs_kwargs=dict(is_include_input_layer=False, is_include_last_layer=False),
        ):
            used_iters = inf_iter
            snapshots.append(
                take_snapshot(
                    model,
                    step=step,
                    phase="learn_infer",
                    inf_iter=inf_iter,
                    sample_mode=args.sample,
                )
            )
    else:
        for inf_iter in _run_phase_updates(
            model,
            args=args,
            update_xs_kwargs=dict(is_include_input_layer=False, is_include_last_layer=False),
        ):
            used_iters = inf_iter
        snapshots.append(
            take_snapshot(model, step=step, phase="learn_done", inf_iter=used_iters, sample_mode=args.sample)
        )

    model.update_ws()
    model.update_vs()
    snapshots.append(
        take_snapshot(model, step=step, phase="weight_update", inf_iter=used_iters, sample_mode=args.sample)
    )


def capture_snapshots(model, xs_all, ys_all, args):
    snapshots = []

    def run_one(step, x_t, y_t):
        _record_predict_phase(model, snapshots, args, step=step, x_t=x_t)
        _record_learn_phase(model, snapshots, args, step=step, x_t=x_t, y_t=y_t)

    if args.mode == "demo":
        x_t = torch.tensor(xs_all[0:1], dtype=torch.float32)
        y_t = torch.tensor(ys_all[0:1], dtype=torch.float32)
        for step in range(args.rounds):
            run_one(step, x_t, y_t)
    else:
        ptr = 0
        for step in range(args.samples):
            end = ptr + args.batch_size
            if end > len(xs_all):
                break
            x_t = torch.tensor(xs_all[ptr:end], dtype=torch.float32)
            y_t = torch.tensor(ys_all[ptr:end], dtype=torch.float32)
            run_one(step, x_t, y_t)
            ptr = end

    return snapshots


def build_payload(args):
    dims, xs_all, ys_all, description = build_dataset(args)
    print(description)
    model = build_model(args, dims)
    snapshots = capture_snapshots(model, xs_all, ys_all, args)
    print(f"Captured {len(snapshots)} frames")
    return {
        "dims": dims,
        "dataset": args.dataset,
        "mode": args.mode,
        "granularity": args.granularity,
        "sample": args.sample,
        "snapshots": snapshots,
    }


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>PCN Visualization</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { min-height: 100vh; background: linear-gradient(180deg, #f9f7f4 0%, #f3eee7 100%); color: #1a1918; font-family: -apple-system,'Segoe UI',system-ui,sans-serif; }
#app { max-width: 1600px; min-height: 100vh; margin: 0 auto; padding: 18px clamp(14px, 2vw, 28px) 32px; }
h1 { font-size: 18px; font-weight: 600; margin-bottom: 4px; }
.sub { font-size: 12px; color: #9b9590; margin-bottom: 12px; }
.info { font-size: 12px; color:#6b6560; margin-bottom: 10px; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
.tag { padding:2px 9px; border-radius:20px; font-size:11px; font-weight:500; border:1px solid transparent; }
.phase-predict_init   { background:#f0fdf4; color:#166534; border-color:#bbf7d0; }
.phase-predict_infer  { background:#dcfce7; color:#15803d; border-color:#86efac; }
.phase-predict_done   { background:#d1fae5; color:#065f46; border-color:#6ee7b7; }
.phase-predict_commit { background:#ecfccb; color:#3f6212; border-color:#bef264; }
.phase-learn_init     { background:#eff4ff; color:#2255cc; border-color:#bdd1fa; }
.phase-learn_infer    { background:#dbeafe; color:#1d4ed8; border-color:#93c5fd; }
.phase-learn_done     { background:#e0e7ff; color:#4338ca; border-color:#c7d2fe; }
.phase-weight_update  { background:#fff7ed; color:#9a4e0a; border-color:#fdd9aa; }
.val { color:#d97757; font-weight:600; }
.net-wrap { display:flex; align-items:center; justify-content:center; margin-bottom:12px; min-height:clamp(360px, 60vh, 760px); background:#fff; border:1px solid #e8e3dc; border-radius:16px; padding:14px; box-shadow:0 8px 30px rgba(120,104,84,.08); overflow:hidden; }
#net { width:100%; height:100%; }
.ctrl { display:flex; align-items:center; gap:8px; flex-wrap:wrap;
  background:#fff; border:1px solid #e8e3dc; border-radius:10px;
  padding:10px 16px; margin-bottom:12px; box-shadow:0 1px 3px rgba(0,0,0,.06); position:sticky; top:12px; z-index:2; backdrop-filter: blur(10px); }
.ctrl button { background:#fff; border:1px solid #ddd8d2; color:#1a1918;
  border-radius:7px; padding:5px 14px; cursor:pointer; font-size:13px; font-weight:500; }
.ctrl button:hover:not(:disabled) { background:#f5ede7; border-color:#d97757; color:#d97757; }
.ctrl button:disabled { opacity:.38; cursor:default; }
.ctrl label { font-size:11px; color:#6b6560; display:flex; align-items:center; gap:5px; cursor:pointer; }
.ctrl input[type=range] { accent-color:#d97757; }
.ctrl input[type=checkbox] { accent-color:#d97757; cursor:pointer; }
.bottom { display:grid; grid-template-columns:minmax(0, 1fr) 250px; gap:14px; align-items:start; }
.charts { display:grid; gap:10px; }
.chart-box { background:#fff; border:1px solid #e8e3dc; border-radius:10px; padding:10px 12px 12px; box-shadow:0 1px 3px rgba(0,0,0,.06); }
.chart-box svg { width:100%; display:block; }
.leg { background:#fff; border:1px solid #e8e3dc; border-radius:10px;
  padding:12px 16px; font-size:11px; color:#6b6560; min-width:220px;
  box-shadow:0 1px 3px rgba(0,0,0,.06); }
.leg h3 { font-size:11px; color:#1a1918; margin-bottom:9px; font-weight:600;
  letter-spacing:.3px; text-transform:uppercase; }
.lr { display:flex; align-items:center; gap:7px; margin:5px 0; }
.dot { width:12px; height:12px; border-radius:50%; display:inline-block; flex-shrink:0; }
hr.dv { border:none; border-top:1px solid #e8e3dc; margin:7px 0; }
@media (max-width: 980px) {
  .bottom { grid-template-columns:1fr; }
  .ctrl { top:8px; }
}
</style>
</head>
<body>
<div id="app">
  <h1>PCN Visualization</h1>
  <div class="sub" id="sub"></div>
  <div class="info" id="info"></div>
  <div class="net-wrap"><div id="net"></div></div>
  <div class="ctrl">
    <button id="b-prev">&#9664;</button>
    <button id="b-play">&#9654; Play</button>
    <button id="b-next">&#9654;</button>
    <input type="range" id="seek" min="0" value="0" style="width:180px;accent-color:#1a1918">
    <label>Speed <span id="spv">8</span>x
      <input type="range" id="speed" min="1" max="50" value="8" style="width:80px">
    </label>
    <label><input type="checkbox" id="chk-w"> Weights</label>
    <label><input type="checkbox" id="chk-v" checked> Values</label>
  </div>
  <div class="bottom">
    <div class="charts">
      <div class="chart-box">
        <div style="font-size:11px;color:#9b9590;margin-bottom:5px;font-weight:500">Display Error &nbsp;Σ|x−v|</div>
        <svg id="echart"></svg>
      </div>
      <div class="chart-box">
        <div style="font-size:11px;color:#9b9590;margin-bottom:5px;font-weight:500">Live Energy In Current Step &nbsp;Σ_l MSE(x_l, v_l)</div>
        <svg id="enchart"></svg>
      </div>
      <div class="chart-box">
        <div style="font-size:11px;color:#9b9590;margin-bottom:5px;font-weight:500">Global Energy Trend &nbsp;Σ_l MSE(x_l, v_l)</div>
        <svg id="enallchart"></svg>
      </div>
    </div>
    <div class="leg">
      <h3>Legend</h3>
      <div class="lr"><span class="dot" style="background:#fff;border:2px solid #333"></span> x — state</div>
      <div class="lr"><span class="dot" style="background:#dbeafe;border:2px solid #2563eb"></span> v — prediction</div>
      <div class="lr"><span class="dot" style="background:#fff7ed;border:2px dashed #ea580c"></span> x* — clamped target</div>
      <div class="lr"><span style="color:#b0aaa4;font-size:15px;font-weight:bold;line-height:1">│</span> layer reference axis</div>
      <hr class="dv">
      <div class="lr"><span style="color:#4e94e8;font-size:15px;font-weight:bold;line-height:1">─</span> positive weight</div>
      <div class="lr"><span style="color:#e85b4e;font-size:15px;font-weight:bold;line-height:1">─</span> negative weight</div>
      <hr class="dv">
      <div class="lr"><span style="color:#22c55e;font-size:13px">─ ─</span> small error</div>
      <div class="lr"><span style="color:#ef4444;font-size:13px">─ ─</span> large error</div>
      <hr class="dv">
      <div id="leg-meta" style="color:#b0aaa4;font-size:10px;line-height:1.8"></div>
    </div>
  </div>
</div>

<script>
const DATA  = __PCN_JSON__;
const DIMS  = DATA.dims;
const L     = DIMS.length;
const snaps = DATA.snapshots;
const TOTAL = snaps.length;

const NR         = 22;
const BASE_GAP   = 24;
const MAX_GAP    = 148;
const TRACK_SPAN = 58;
const INTER_GAP  = 170;
const VERT_SP    = 72;
const MX         = 88;
const MY         = 60;

function robustScale(values, q = 0.9) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return 1;
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1))));
  const qv = sorted[idx];
  const mx = sorted[sorted.length - 1];
  return Math.max(0.001, qv > 0 ? qv : (mx > 0 ? mx : 1));
}

const GERR = DIMS.map((d, l) => {
  if (l === 0) return new Array(d).fill(1);
  return Array.from({length: d}, (_, i) => {
    const errors = snaps.map(s => Math.abs(s.xs[l][i] - s.vs[l][i]));
    return robustScale(errors);
  });
});

const GVAL = DIMS.map((d, l) => (
  Array.from({length: d}, (_, i) => {
    let mx = 1e-6;
    for (const s of snaps) {
      mx = Math.max(mx, Math.abs(s.xs[l][i]));
      if (l > 0) mx = Math.max(mx, Math.abs(s.vs[l][i]));
    }
    return mx;
  })
));

let GMAX_W = 0.01;
for (const s of snaps)
  for (const W of s.weights)
    for (const row of W)
      for (const w of row) GMAX_W = Math.max(GMAX_W, Math.abs(w));

const MAX_DIM = Math.max(...DIMS);
const SVG_H   = MAX_DIM * VERT_SP + MY * 2;
const CY      = SVG_H / 2;

const REF_X = new Array(L).fill(null);
const X0_X = MX;
let cursor = X0_X + INTER_GAP;
for (let l = 1; l < L; l++) {
  REF_X[l] = cursor;
  cursor += INTER_GAP;
}
const SVG_W = cursor - INTER_GAP + MX;

function nodeY(l, i) {
  return CY + (i - (DIMS[l] - 1) / 2) * VERT_SP;
}

function signedValueShift(l, i, value) {
  return (value / GVAL[l][i]) * TRACK_SPAN;
}

function errNorm(l, i, e) {
  return Math.min(1, Math.abs(e) / GERR[l][i]);
}

function errColor(n) {
  const r = Math.round(34  + 196 * n);
  const g = Math.round(197 - 147 * n);
  const b = Math.round(94  -  44 * n);
  return `rgb(${r},${g},${b})`;
}

function fmt(v) {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

function maxAbsDiff(a, b) {
  let mx = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    mx = Math.max(mx, Math.abs(a[i] - b[i]));
  }
  return mx;
}

function buildDeltaSummary(index) {
  if (index <= 0) return '';
  const cur = snaps[index];
  const prev = snaps[index - 1];
  if (!prev || prev.step !== cur.step) return '';

  const parts = [];
  for (let l = 1; l < L; l++) {
    const dx = maxAbsDiff(cur.xs[l], prev.xs[l]);
    const dv = maxAbsDiff(cur.vs[l], prev.vs[l]);
    const layerName = l === L - 1 ? `L${l} out` : `L${l} hid`;
    parts.push(`${layerName} Δx=${fmt(dx)} Δv=${fmt(dv)}`);
  }
  return parts.join(' | ');
}

function renderNet(snap, showW, showVals) {
  const {xs, vs, weights} = snap;
  const pos = DIMS.map((d, l) => {
    if (l === 0) {
      return {
        ref: X0_X,
        vP: [],
        xP: Array.from({length: d}, (_, i) => ({x: X0_X, y: nodeY(0, i)})),
        er: [],
      };
    }
    const er = Array.from({length: d}, (_, i) => xs[l][i] - vs[l][i]);
    const xP = Array.from({length: d}, (_, i) => ({
      x: REF_X[l] + signedValueShift(l, i, xs[l][i]),
      y: nodeY(l, i),
    }));
    const vP = Array.from({length: d}, (_, i) => ({
      x: REF_X[l] + signedValueShift(l, i, vs[l][i]),
      y: nodeY(l, i),
    }));
    return {ref: REF_X[l], vP, xP, er};
  });

  let s = `<svg viewBox="0 0 ${SVG_W} ${SVG_H}" preserveAspectRatio="xMidYMid meet" `
        + `style="width:100%;height:min(100%,${SVG_H}px);display:block">`;

  for (let l = 1; l < L; l++) {
    const x = pos[l].ref.toFixed(1);
    s += `<line x1="${x}" y1="${(MY * 0.7).toFixed(1)}" x2="${x}" y2="${(SVG_H - MY * 0.8).toFixed(1)}" `
       + `stroke="#e8e3dc" stroke-width="1.5" stroke-dasharray="4,5"/>`;
  }

  for (let l = 0; l < L - 1; l++) {
    const W = weights[l];
    for (let i = 0; i < DIMS[l]; i++) {
      for (let j = 0; j < DIMS[l + 1]; j++) {
        const w = W[j][i];
        const norm = Math.abs(w) / GMAX_W;
        const sw = (0.5 + 4.5 * norm).toFixed(2);
        const op = (0.1 + 0.7 * norm).toFixed(2);
        const col = w >= 0 ? '#4e94e8' : '#e85b4e';
        const fr = pos[l].xP[i];
        const to = pos[l + 1].vP[j];
        s += `<line x1="${fr.x.toFixed(1)}" y1="${fr.y.toFixed(1)}" `
           + `x2="${to.x.toFixed(1)}" y2="${to.y.toFixed(1)}" `
           + `stroke="${col}" stroke-width="${sw}" opacity="${op}"/>`;
        if (showW) {
          const mx = ((fr.x + to.x) / 2).toFixed(1);
          const my = ((fr.y + to.y) / 2 - 4).toFixed(1);
          s += `<text x="${mx}" y="${my}" text-anchor="middle" font-size="8" `
             + `fill="${col}" opacity="0.8">${w.toFixed(2)}</text>`;
        }
      }
    }
  }

  for (let l = 1; l < L; l++) {
    for (let i = 0; i < DIMS[l]; i++) {
      const vp = pos[l].vP[i];
      const xp = pos[l].xP[i];
      const e = pos[l].er[i];
      const dir = xp.x >= vp.x ? 1 : -1;
      const x1 = (vp.x + dir * NR).toFixed(1);
      const x2 = (xp.x - dir * NR).toFixed(1);
      const y = vp.y.toFixed(1);
      const col = errColor(errNorm(l, i, e));
      s += `<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" `
         + `stroke="${col}" stroke-width="2.5" stroke-dasharray="6,3" opacity="0.85"/>`;
    }
  }

  for (let l = 1; l < L; l++) {
    for (let i = 0; i < DIMS[l]; i++) {
      const p = pos[l].vP[i];
      const v = vs[l][i];
      const cx = p.x.toFixed(1);
      const cy = p.y.toFixed(1);
      s += `<circle cx="${cx}" cy="${cy}" r="${NR}" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>`;
      if (showVals) {
        s += `<text x="${cx}" y="${(p.y + NR + 16).toFixed(1)}" text-anchor="middle" `
           + `font-size="10" fill="#1e40af" font-weight="600">v=${fmt(v)}</text>`;
      }
    }
  }

  for (let l = 0; l < L; l++) {
    for (let i = 0; i < DIMS[l]; i++) {
      const p = pos[l].xP[i];
      const xv = xs[l][i];
      const cx = p.x.toFixed(1);
      const cy = p.y.toFixed(1);
      const isPinnedOutput = (l === L - 1) && (snap.phase.startsWith('learn') || snap.phase === 'weight_update');
      const fill = isPinnedOutput ? '#fff7ed' : '#fff';
      const stroke = isPinnedOutput ? '#ea580c' : '#333';
      const dash = isPinnedOutput ? ' stroke-dasharray="6,3"' : '';
      s += `<circle cx="${cx}" cy="${cy}" r="${NR}" fill="${fill}" stroke="${stroke}" stroke-width="2"${dash}/>`;
      if (showVals) {
        s += `<text x="${cx}" y="${(p.y + 4).toFixed(1)}" text-anchor="middle" `
           + `font-size="10" fill="#1a1918" font-weight="600">${fmt(xv)}</text>`;
      }
    }
  }

  for (let l = 0; l < L; l++) {
    let lx;
    let lbl;
    if (l === 0) {
      lx = X0_X;
      lbl = `L0 · input ℝ${DIMS[0]}`;
    } else {
      lx = REF_X[l];
      lbl = l === L - 1 ? `L${l} · output ℝ${DIMS[l]}` : `L${l} · hidden ℝ${DIMS[l]}`;
    }
    s += `<text x="${lx.toFixed(1)}" y="${SVG_H - 10}" text-anchor="middle" `
       + `font-size="11" fill="#c9c3bc" font-weight="bold" `
       + `font-family="ui-monospace,monospace">${lbl}</text>`;
  }

  s += '</svg>';
  return s;
}

function chartWidth() {
  const charts = document.querySelector('.charts');
  if (!charts) return 640;
  return Math.max(430, Math.min(940, charts.clientWidth - 24));
}

function initErrorChart() {
  const W = chartWidth(), H = 120, PX = 32, PY = 14;
  const errs = snaps.map(s => s.total_error);
  const maxE = Math.max(0.01, ...errs);
  const n = errs.length;
  const ex = i => PX + (i / Math.max(n - 1, 1)) * (W - PX * 2);
  const ey = e => H - PY - (e / maxE) * (H - PY * 2);

  const path = errs.map((e, i) => `${i === 0 ? 'M' : 'L'}${ex(i).toFixed(1)},${ey(e).toFixed(1)}`).join(' ');
  const fill = `${path} L${ex(n - 1)},${H - PY} L${ex(0)},${H - PY} Z`;

  const gridLines = [0.25, 0.5, 0.75].map(t => {
    const gy = (PY + t * (H - PY * 2)).toFixed(1);
    return `<line x1="${PX}" y1="${gy}" x2="${W - PX}" y2="${gy}" stroke="#f0ece7" stroke-width="1"/>`;
  }).join('');

  const bounds = snaps
    .map((s, i) => (s.phase === 'weight_update' ? i : -1))
    .filter(i => i >= 0)
    .map(bi => {
      const bx = ex(bi).toFixed(1);
      return `<line x1="${bx}" y1="${PY}" x2="${bx}" y2="${H - PY}" stroke="#e8e3dc" stroke-width="1" stroke-dasharray="3,3"/>`;
    }).join('');

  const ec = document.getElementById('echart');
  ec.setAttribute('width', W);
  ec.setAttribute('height', H);
  ec.innerHTML = `
    ${gridLines}
    ${bounds}
    <path d="${path}" fill="none" stroke="#d97757" stroke-width="2" opacity="0.9"/>
    <path d="${fill}" fill="#d97757" opacity="0.06"/>
    <text x="${PX}" y="12" font-size="9" fill="#c9c3bc">${maxE.toFixed(3)}</text>
    <text x="${PX}" y="${H - 4}" font-size="9" fill="#c9c3bc">0</text>
    <g id="ec-cur"></g>
  `;

  return function updateCursor(i) {
    const cx = ex(i).toFixed(1);
    const cy = ey(errs[i] ?? 0).toFixed(1);
    const tx = Math.min(parseFloat(cx) + 6, W - 40).toFixed(1);
    const ty = Math.max(parseFloat(cy) - 5, PY + 10).toFixed(1);
    document.getElementById('ec-cur').innerHTML = `
      <line x1="${cx}" y1="${PY}" x2="${cx}" y2="${H - PY}"
            stroke="#1a1918" stroke-width="1" stroke-dasharray="3,3" opacity="0.4"/>
      <circle cx="${cx}" cy="${cy}" r="4" fill="#d97757" stroke="#fff" stroke-width="1.5"/>
      <text x="${tx}" y="${ty}" font-size="9" fill="#d97757" font-weight="600">
        ${(errs[i] ?? 0).toFixed(3)}
      </text>
    `;
  };
}

function getStepBounds(index) {
  const step = snaps[index]?.step;
  if (step == null) return [0, 0];
  let start = index;
  let end = index;
  while (start > 0 && snaps[start - 1].step === step) start -= 1;
  while (end < TOTAL - 1 && snaps[end + 1].step === step) end += 1;
  return [start, end];
}

function renderEnergyChart(index) {
  const W = chartWidth(), H = 120, PX = 32, PY = 14;
  const [start, end] = getStepBounds(index);
  const stepSnaps = snaps.slice(start, end + 1);
  const energies = stepSnaps.map(s => s.energy);
  const maxE = Math.max(0.01, ...energies);
  const n = energies.length;
  const ex = i => PX + (i / Math.max(n - 1, 1)) * (W - PX * 2);
  const ey = e => H - PY - (e / maxE) * (H - PY * 2);
  const localIndex = index - start;

  const path = energies.map((e, i) => `${i === 0 ? 'M' : 'L'}${ex(i).toFixed(1)},${ey(e).toFixed(1)}`).join(' ');
  const fill = `${path} L${ex(n - 1)},${H - PY} L${ex(0)},${H - PY} Z`;

  const gridLines = [0.25, 0.5, 0.75].map(t => {
    const gy = (PY + t * (H - PY * 2)).toFixed(1);
    return `<line x1="${PX}" y1="${gy}" x2="${W - PX}" y2="${gy}" stroke="#f0ece7" stroke-width="1"/>`;
  }).join('');

  const bounds = stepSnaps
    .map((s, i) => (s.phase === 'weight_update' || s.phase === 'predict_commit' ? i : -1))
    .filter(i => i >= 0)
    .map(bi => {
      const bx = ex(bi).toFixed(1);
      return `<line x1="${bx}" y1="${PY}" x2="${bx}" y2="${H - PY}" stroke="#e8e3dc" stroke-width="1" stroke-dasharray="3,3"/>`;
    }).join('');

  const cx = ex(localIndex).toFixed(1);
  const cy = ey(energies[localIndex] ?? 0).toFixed(1);
  const tx = Math.min(parseFloat(cx) + 6, W - 44).toFixed(1);
  const ty = Math.max(parseFloat(cy) - 5, PY + 10).toFixed(1);

  const en = document.getElementById('enchart');
  en.setAttribute('width', W);
  en.setAttribute('height', H);
  en.innerHTML = `
    ${gridLines}
    ${bounds}
    <path d="${path}" fill="none" stroke="#7c3aed" stroke-width="2" opacity="0.9"/>
    <path d="${fill}" fill="#7c3aed" opacity="0.06"/>
    <text x="${PX}" y="12" font-size="9" fill="#c9c3bc">${maxE.toFixed(3)}</text>
    <text x="${PX}" y="${H - 4}" font-size="9" fill="#c9c3bc">0</text>
    <text x="${W - PX}" y="12" text-anchor="end" font-size="9" fill="#c9c3bc">step ${snaps[index].step + 1} live</text>
    <line x1="${cx}" y1="${PY}" x2="${cx}" y2="${H - PY}"
          stroke="#1a1918" stroke-width="1" stroke-dasharray="3,3" opacity="0.4"/>
    <circle cx="${cx}" cy="${cy}" r="4" fill="#7c3aed" stroke="#fff" stroke-width="1.5"/>
    <text x="${tx}" y="${ty}" font-size="9" fill="#7c3aed" font-weight="600">
      ${(energies[localIndex] ?? 0).toFixed(4)}
    </text>
  `;
}

function initGlobalEnergyChart() {
  const W = chartWidth(), H = 120, PX = 32, PY = 14;
  const energies = snaps.map(s => s.energy);
  const maxE = Math.max(0.01, ...energies);
  const n = energies.length;
  const ex = i => PX + (i / Math.max(n - 1, 1)) * (W - PX * 2);
  const ey = e => H - PY - (e / maxE) * (H - PY * 2);

  const path = energies.map((e, i) => `${i === 0 ? 'M' : 'L'}${ex(i).toFixed(1)},${ey(e).toFixed(1)}`).join(' ');
  const fill = `${path} L${ex(n - 1)},${H - PY} L${ex(0)},${H - PY} Z`;

  const gridLines = [0.25, 0.5, 0.75].map(t => {
    const gy = (PY + t * (H - PY * 2)).toFixed(1);
    return `<line x1="${PX}" y1="${gy}" x2="${W - PX}" y2="${gy}" stroke="#f0ece7" stroke-width="1"/>`;
  }).join('');

  const bounds = snaps
    .map((s, i) => (s.phase === 'weight_update' ? i : -1))
    .filter(i => i >= 0)
    .map(bi => {
      const bx = ex(bi).toFixed(1);
      return `<line x1="${bx}" y1="${PY}" x2="${bx}" y2="${H - PY}" stroke="#e8e3dc" stroke-width="1" stroke-dasharray="3,3"/>`;
    }).join('');

  const en = document.getElementById('enallchart');
  en.setAttribute('width', W);
  en.setAttribute('height', H);
  en.innerHTML = `
    ${gridLines}
    ${bounds}
    <path d="${path}" fill="none" stroke="#6d28d9" stroke-width="2" opacity="0.9"/>
    <path d="${fill}" fill="#6d28d9" opacity="0.06"/>
    <text x="${PX}" y="12" font-size="9" fill="#c9c3bc">${maxE.toFixed(3)}</text>
    <text x="${PX}" y="${H - 4}" font-size="9" fill="#c9c3bc">0</text>
    <g id="enall-cur"></g>
  `;

  return function updateCursor(i) {
    const cx = ex(i).toFixed(1);
    const cy = ey(energies[i] ?? 0).toFixed(1);
    const tx = Math.min(parseFloat(cx) + 6, W - 44).toFixed(1);
    const ty = Math.max(parseFloat(cy) - 5, PY + 10).toFixed(1);
    document.getElementById('enall-cur').innerHTML = `
      <line x1="${cx}" y1="${PY}" x2="${cx}" y2="${H - PY}"
            stroke="#1a1918" stroke-width="1" stroke-dasharray="3,3" opacity="0.4"/>
      <circle cx="${cx}" cy="${cy}" r="4" fill="#6d28d9" stroke="#fff" stroke-width="1.5"/>
      <text x="${tx}" y="${ty}" font-size="9" fill="#6d28d9" font-weight="600">
        ${(energies[i] ?? 0).toFixed(4)}
      </text>
    `;
  };
}

let idx = 0;
let playing = false;
let speed = 8;
let timer = null;
let showW = false;
let showVals = true;

let updateCursor = null;
let updateGlobalEnCursor = null;

function refreshCharts() {
  updateCursor = initErrorChart();
  updateGlobalEnCursor = initGlobalEnergyChart();
}

function render() {
  const snap = snaps[idx];
  const pc = `tag phase-${snap.phase}`;
  const batchMetric = snap.batch_size > 1
    ? `<span>batch Σ|x−v| <span class="val">${snap.batch_total_error.toFixed(4)}</span></span>`
    : '';
  const phaseHint = (snap.phase.startsWith('learn') || snap.phase === 'weight_update')
    ? `<span>output x is <span class="val">clamped</span> to target</span>`
    : '';
  const deltaHint = buildDeltaSummary(idx);
  document.getElementById('info').innerHTML =
    `<span>Step <span class="val">${snap.step + 1}</span></span>` +
    `<span class="${pc}">${snap.phase}</span>` +
    `<span>iter <span class="val">${snap.inf_iter}</span></span>` +
    `<span>frame <span class="val">${idx + 1}</span>/${TOTAL}</span>` +
    `<span>Σ|x−v| <span class="val">${snap.total_error.toFixed(4)}</span></span>` +
    `<span>E <span class="val">${snap.energy.toFixed(4)}</span></span>` +
    batchMetric +
    phaseHint +
    (deltaHint ? `<span>${deltaHint}</span>` : '');
  document.getElementById('net').innerHTML = renderNet(snap, showW, showVals);
  document.getElementById('seek').value = idx;
  updateCursor(idx);
  renderEnergyChart(idx);
  updateGlobalEnCursor(idx);
  document.getElementById('b-prev').disabled = playing || idx === 0;
  document.getElementById('b-next').disabled = playing || idx === TOTAL - 1;
}

document.getElementById('sub').textContent =
  `Predictive Coding Network · ${DATA.dataset} · dims ${DIMS.join(' → ')} · ${DATA.mode} mode · ${DATA.granularity}`;
document.getElementById('leg-meta').innerHTML =
  `<div>dataset: ${DATA.dataset}</div>` +
  `<div>dims: ${DIMS.join(' → ')}</div>` +
  `<div>mode: ${DATA.mode} | sample: ${DATA.sample}</div>` +
  `<div>track: x-driven, gap encodes x-v</div>`;
document.getElementById('seek').max = TOTAL - 1;
refreshCharts();
render();

function startPlay() {
  timer = setInterval(() => {
    if (idx >= TOTAL - 1) {
      stopPlay();
      return;
    }
    idx += 1;
    render();
  }, Math.max(20, Math.round(1000 / speed)));
}

function stopPlay() {
  playing = false;
  clearInterval(timer);
  document.getElementById('b-play').textContent = '▶ Play';
  render();
}

document.getElementById('b-prev').addEventListener('click', () => {
  idx = Math.max(0, idx - 1);
  render();
});
document.getElementById('b-next').addEventListener('click', () => {
  idx = Math.min(TOTAL - 1, idx + 1);
  render();
});
document.getElementById('b-play').addEventListener('click', () => {
  playing = !playing;
  document.getElementById('b-play').textContent = playing ? '⏸ Pause' : '▶ Play';
  if (playing) startPlay();
  else stopPlay();
});
document.getElementById('seek').addEventListener('input', e => {
  if (playing) {
    playing = false;
    clearInterval(timer);
    document.getElementById('b-play').textContent = '▶ Play';
  }
  idx = +e.target.value;
  render();
});
document.getElementById('speed').addEventListener('input', e => {
  speed = +e.target.value;
  document.getElementById('spv').textContent = speed;
  if (playing) {
    clearInterval(timer);
    startPlay();
  }
});
document.getElementById('chk-w').addEventListener('change', e => {
  showW = e.target.checked;
  render();
});
document.getElementById('chk-v').addEventListener('change', e => {
  showVals = e.target.checked;
  render();
});
window.addEventListener('resize', () => {
  refreshCharts();
  render();
});
</script>
</body>
</html>
"""


def build_html(payload):
    json_str = json.dumps(payload, separators=(",", ":"))
    return HTML.replace("__PCN_JSON__", json_str)


def write_html(payload, out_path):
    out = Path(out_path)
    out.write_text(build_html(payload), encoding="utf-8")
    return out
