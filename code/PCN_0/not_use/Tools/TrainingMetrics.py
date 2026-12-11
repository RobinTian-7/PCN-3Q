from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np


def _to_float(x) -> float:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu().item())
    except Exception:
        pass
    return float(x)


def _sparkline(values: Sequence[float], *, width: int = 80, charset: str = " .:-=+*#%@") -> str:
    vals = np.asarray(list(values), dtype=np.float64)
    if vals.size == 0:
        return ""

    if width is not None and width > 0 and vals.size > width:
        idx = np.linspace(0, vals.size - 1, num=width).round().astype(int)
        vals = vals[idx]

    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return "?" * int(vals.size)
    if vmax == vmin:
        return charset[len(charset) // 2] * int(vals.size)

    bins = len(charset) - 1
    scaled = (vals - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    idx = np.floor(scaled * bins + 1e-12).astype(int)
    return "".join(charset[i] for i in idx)


def corresponding_wb_wf_product_2norms(
    model,
    *,
    mode: str = "hadamard",
) -> list[float]:
    """
    计算每一层“对应位置”的 W_b 与 W_f 的乘积的 2-norm（L2/Frobenius）。

    - mode="hadamard"：逐元素对应乘积，即 W_b[l] ⊙ W_f[l]^T
      这里“对应位置”按 (i,j) 对应 W_b[l][i,j] 与 W_f[l][j,i] 来理解。

    返回: 长度为 L 的 list，每个元素是该层的 ||·||_2。
    """
    import torch

    if not hasattr(model, "W_b") or not hasattr(model, "W_f"):
        raise AttributeError("model must have attributes `W_b` and `W_f`.")

    W_b = list(model.W_b)
    W_f = list(model.W_f)
    if len(W_b) != len(W_f):
        raise ValueError(f"len(W_b) != len(W_f): {len(W_b)} vs {len(W_f)}")

    norms: list[float] = []
    for wb, wf in zip(W_b, W_f):
        if mode == "hadamard":
            prod = wb * wf.T
            val = torch.linalg.vector_norm(prod.reshape(-1), ord=2)
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")
        norms.append(_to_float(val))
    return norms


@dataclass
class TrainingMetricsHistory:
    """
    记录训练过程中的指标:
    - energy: 每 step 的能量值
    - wbwf_prod_2norm: 每 step、每层的 ||W_b ⊙ W_f^T||_2
    """

    steps: list[int] = field(default_factory=list)
    energy: list[float] = field(default_factory=list)
    wbwf_prod_2norm: list[list[float]] = field(default_factory=list)

    def append(self, *, step: int, energy, wbwf_prod_2norm: Sequence[float]) -> None:
        self.steps.append(int(step))
        self.energy.append(_to_float(energy))
        self.wbwf_prod_2norm.append([float(v) for v in wbwf_prod_2norm])

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        steps = np.asarray(self.steps, dtype=np.int64)
        energy = np.asarray(self.energy, dtype=np.float64)
        wbwf = np.asarray(self.wbwf_prod_2norm, dtype=np.float64)
        return steps, energy, wbwf

    def save_npz(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        steps, energy, wbwf = self.as_arrays()
        np.savez(path, steps=steps, energy=energy, wbwf_prod_2norm=wbwf)
        return path

    def save_csv(self, path: str | Path) -> Path:
        """
        保存成 CSV：列为 step, energy, layer_0, layer_1, ...
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        steps, energy, wbwf = self.as_arrays()

        n_layers = 0 if wbwf.ndim != 2 else wbwf.shape[1]
        header = ["step", "energy"] + [f"layer_{i}" for i in range(n_layers)]
        data = np.concatenate([steps[:, None], energy[:, None], wbwf], axis=1) if n_layers else np.concatenate(
            [steps[:, None], energy[:, None]], axis=1
        )
        np.savetxt(path, data, delimiter=",", header=",".join(header), comments="")
        return path

    @classmethod
    def load_npz(cls, path: str | Path) -> "TrainingMetricsHistory":
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            steps = data["steps"].astype(np.int64).tolist()
            energy = data["energy"].astype(np.float64).tolist()
            wbwf = data["wbwf_prod_2norm"].astype(np.float64).tolist()
        return cls(steps=steps, energy=energy, wbwf_prod_2norm=wbwf)


class TrainingMetricsVisualizer:
    """
    把 TrainingMetricsHistory 画成曲线。

    用法（训练循环里）:
        vis = TrainingMetricsVisualizer(n_layers=len(model.W_f), live=True)
        ...
        vis.update(step=global_step, energy=e, wbwf_prod_2norm=norms)
        ...
        vis.save(fig_path="runs/3q_metrics.png", npz_path="runs/3q_metrics.npz")
    """

    def __init__(
        self,
        *,
        n_layers: int,
        live: bool = True,
        rolling: int | None = None,
        figsize: tuple[float, float] = (12.0, 4.0),
    ) -> None:
        self.n_layers = int(n_layers)
        self.live = bool(live)
        self.rolling = rolling
        self.history = TrainingMetricsHistory()

        self._fig = None
        self._ax_energy = None
        self._ax_norm = None
        self._energy_line = None
        self._norm_lines = None
        self._matplotlib_ok = False

        if self.live:
            try:
                import matplotlib.pyplot as plt
            except Exception:
                # matplotlib 不可用时：仍可记录/保存 npz/csv，并用 txt sparkline 作为可视化 fallback
                self.live = False
                return

            plt.ion()
            fig, (ax_energy, ax_norm) = plt.subplots(1, 2, figsize=figsize)
            self._fig = fig
            self._ax_energy = ax_energy
            self._ax_norm = ax_norm
            self._matplotlib_ok = True

            (energy_line,) = ax_energy.plot([], [], label="energy")
            ax_energy.set_title("Energy")
            ax_energy.set_xlabel("step")
            ax_energy.set_ylabel("energy")
            ax_energy.grid(True)
            ax_energy.legend()
            self._energy_line = energy_line

            norm_lines = []
            for l in range(self.n_layers):
                (line,) = ax_norm.plot([], [], label=f"layer {l}")
                norm_lines.append(line)
            ax_norm.set_title("||W_b ⊙ W_f^T||_2 (per layer)")
            ax_norm.set_xlabel("step")
            ax_norm.set_ylabel("2-norm")
            ax_norm.grid(True)
            ax_norm.legend()
            self._norm_lines = norm_lines

            fig.tight_layout()
            fig.show()

    def update(self, *, step: int, energy, wbwf_prod_2norm: Sequence[float]) -> None:
        if len(wbwf_prod_2norm) != self.n_layers:
            raise ValueError(
                f"Expected wbwf_prod_2norm with length {self.n_layers}, got {len(wbwf_prod_2norm)}"
            )
        self.history.append(step=step, energy=energy, wbwf_prod_2norm=wbwf_prod_2norm)

        if not self.live:
            return

        import matplotlib.pyplot as plt

        steps, energy_arr, wbwf_arr = self.history.as_arrays()
        if self.rolling and self.rolling > 1:
            window = int(self.rolling)

            def smooth(a: np.ndarray) -> np.ndarray:
                if a.size < window:
                    return a
                kernel = np.ones(window, dtype=np.float64) / window
                return np.convolve(a, kernel, mode="valid")

            energy_s = smooth(energy_arr)
            steps_e = steps[-energy_s.size :]
        else:
            steps_e, energy_s = steps, energy_arr

        self._energy_line.set_data(steps_e, energy_s)
        self._ax_energy.relim()
        self._ax_energy.autoscale_view()

        for l, line in enumerate(self._norm_lines):
            y = wbwf_arr[:, l]
            line.set_data(steps, y)
        self._ax_norm.relim()
        self._ax_norm.autoscale_view()

        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()
        plt.pause(0.001)

    def save(
        self,
        *,
        fig_path: str | Path | None = None,
        npz_path: str | Path | None = None,
        csv_path: str | Path | None = None,
    ) -> None:
        if npz_path is not None:
            self.history.save_npz(npz_path)

        if csv_path is not None:
            self.history.save_csv(csv_path)

        if fig_path is not None:
            fig_path = Path(fig_path)
            fig_path.parent.mkdir(parents=True, exist_ok=True)

            # 优先用 matplotlib 生成图片；不可用时写 txt sparkline
            if self._fig is not None and self._matplotlib_ok:
                self._fig.savefig(fig_path, dpi=150, bbox_inches="tight")
                return

            try:
                import matplotlib.pyplot as plt  # noqa: F401
            except Exception:
                steps, energy_arr, wbwf_arr = self.history.as_arrays()
                out_path = fig_path if fig_path.suffix.lower() == ".txt" else fig_path.with_suffix(".txt")
                lines = []
                lines.append("Energy:")
                lines.append(_sparkline(energy_arr.tolist(), width=120))
                lines.append(f"last_energy={float(energy_arr[-1]) if energy_arr.size else 'n/a'}")
                lines.append("")
                lines.append("||W_b ⊙ W_f^T||_2 (per layer):")
                if wbwf_arr.ndim == 2 and wbwf_arr.shape[1] > 0:
                    for l in range(wbwf_arr.shape[1]):
                        series = wbwf_arr[:, l].tolist()
                        lines.append(f"layer {l}: {_sparkline(series, width=120)}  last={series[-1] if series else 'n/a'}")
                out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return

            steps, energy_arr, wbwf_arr = self.history.as_arrays()
            import matplotlib.pyplot as plt

            fig, (ax_energy, ax_norm) = plt.subplots(1, 2, figsize=(12.0, 4.0))

            ax_energy.plot(steps, energy_arr, label="energy")
            ax_energy.set_title("Energy")
            ax_energy.set_xlabel("step")
            ax_energy.set_ylabel("energy")
            ax_energy.grid(True)
            ax_energy.legend()

            for l in range(wbwf_arr.shape[1]):
                ax_norm.plot(steps, wbwf_arr[:, l], label=f"layer {l}")
            ax_norm.set_title("||W_b ⊙ W_f^T||_2 (per layer)")
            ax_norm.set_xlabel("step")
            ax_norm.set_ylabel("2-norm")
            ax_norm.grid(True)
            ax_norm.legend()

            fig.tight_layout()
            fig.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
