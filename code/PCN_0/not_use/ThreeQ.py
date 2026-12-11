import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available on this machine/PyTorch build.")
        return torch.device("mps")
    if device_arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {device_arg}")


class ThreeQModel(nn.Module):


    def __init__(
        self,
        input_dim,
        hidden_sizes,
        output_dim,
        *,
        device="cpu",
        seed=42,
        weight_init_scale=0.1,
        state_init_scale=0.1,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.hidden_sizes = list(hidden_sizes)
        self.dims = [int(input_dim)] + [int(h) for h in self.hidden_sizes] + [int(output_dim)]
        self.n_layers = len(self.dims)
        self.last = self.n_layers - 1
        self.state_init_scale = float(state_init_scale)

        torch.manual_seed(seed)

        self.W_f = nn.ParameterList(
            [
                nn.Parameter(torch.randn(self.dims[l], self.dims[l + 1], device=self.device) * weight_init_scale)
                for l in range(self.n_layers - 1)
            ]
        )
        self.W_b = nn.ParameterList(
            [
                nn.Parameter(torch.randn(self.dims[l + 1], self.dims[l], device=self.device) * weight_init_scale)
                for l in range(self.n_layers - 1)
            ]
        )

        self.x_states = []

    @classmethod
    def from_dims(cls, dims, **kwargs):
        dims = list(dims)
        if len(dims) < 2:
            raise ValueError("dims should contain at least [input_dim, output_dim].")
        return cls(dims[0], dims[1:-1], dims[-1], **kwargs)

    def _prepare_batch(self, x):
        x = x.to(self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return x

    def _state_at(self, l, x_input):
        return x_input if l == 0 else self.x_states[l - 1]

    def _init_states(self, batch_size, mode="randn"):
        self.x_states = []
        for d in self.dims[1:]:
            if mode == "zeros":
                state = torch.zeros(batch_size, d, device=self.device)
            elif mode == "randn":
                state = torch.randn(batch_size, d, device=self.device) * self.state_init_scale
            else:
                raise ValueError(f"Unsupported init mode: {mode}")
            self.x_states.append(state)

    def _compute_vf_vb(self, x_input):
        vf = [None] * self.n_layers
        vb = [None] * self.n_layers

        vf[0] = x_input
        for l in range(1, self.n_layers):
            vf[l] = self._state_at(l - 1, x_input) @ self.W_f[l - 1]

        for l in range(self.n_layers - 1):
            vb[l] = self._state_at(l + 1, x_input) @ self.W_b[l]
        vb[self.last] = vf[self.last]

        return vf, vb

    def energy(self, x_input, target=None):
        x_input = self._prepare_batch(x_input)
        if not self.x_states:
            raise RuntimeError("States are empty. Run inference/train_step first.")

        if target is not None:
            target = self._prepare_batch(target)

        vf, vb = self._compute_vf_vb(x_input)
        energy = 0.0
        for l in range(self.n_layers):
            if l == self.last and target is not None:
                x_l = target
            else:
                x_l = self._state_at(l, x_input)

            if l > 0:
                energy = energy + F.mse_loss(vf[l], x_l)
            if l < self.last:
                energy = energy + F.mse_loss(vb[l], x_l)
        return energy

    @torch.no_grad()
    def relax_x(self, x_input, *, target=None, n_steps=100, lr_x=0.01, method="mean"):
        x_input = self._prepare_batch(x_input)
        if target is not None:
            target = self._prepare_batch(target)

        for _ in range(n_steps):
            vf, vb = self._compute_vf_vb(x_input)
            for l in range(1, self.n_layers):
                x_l = self.x_states[l - 1]

                if target is not None and l == self.last:
                    x_l.copy_(target)
                    continue

                if method == "mean":
                    if l < self.last:
                        x_l.copy_(0.5 * (vf[l] + vb[l]))
                    else:
                        x_l.copy_(vf[l])
                elif method == "energy":
                    if l < self.last:
                        grad = 2.0 * x_l - vf[l] - vb[l]
                    else:
                        grad = x_l - vf[l]
                    x_l.add_(-lr_x * grad)
                else:
                    raise ValueError(f"Unsupported x update method: {method}")

            if target is not None:
                self.x_states[-1].copy_(target)

    @torch.no_grad()
    def update_weights(self, x_input, *, target=None, n_steps=1, lr_w=1e-3):
        x_input = self._prepare_batch(x_input)
        if target is not None:
            target = self._prepare_batch(target)
            self.x_states[-1].copy_(target)

        batch_size = x_input.size(0)
        for _ in range(n_steps):
            vf, vb = self._compute_vf_vb(x_input)

            # Forward weights: W_f[l] -= lr_w * pre^T * (v_f - x_post)
            for l in range(self.n_layers - 1):
                pre = self._state_at(l, x_input)
                x_post = self._state_at(l + 1, x_input)
                err = vf[l + 1] - x_post
                dW = pre.t() @ err / batch_size
                self.W_f[l].add_(-lr_w * dW)

            # Backward weights: W_b[l] -= lr_w * pre^T * (v_b - x_down)
            for l in range(self.n_layers - 1):
                pre = self._state_at(l + 1, x_input)
                x_down = self._state_at(l, x_input)
                err = vb[l] - x_down
                dW = pre.t() @ err / batch_size
                self.W_b[l].add_(-lr_w * dW)

    def inference(
        self,
        x_input,
        *,
        x_update="mean",
        n_x_steps=100,
        lr_x=0.01,
        n_w_steps=0,
        lr_w=1e-3,
        init_mode="randn",
    ):
        x_input = self._prepare_batch(x_input)
        self._init_states(x_input.size(0), mode=init_mode)

        # Prediction phase: clamp input only.
        self.relax_x(x_input, target=None, n_steps=n_x_steps, lr_x=lr_x, method=x_update)
        if n_w_steps > 0:
            self.update_weights(x_input, target=None, n_steps=n_w_steps, lr_w=lr_w)

        return self.x_states[-1].detach().clone()

    def train_step(
        self,
        x_input,
        target,
        *,
        x_update="mean",
        n_x_steps=100,
        lr_x=0.01,
        lr_w=1e-3,
        init_mode="randn",
    ):
        x_input = self._prepare_batch(x_input)
        target = self._prepare_batch(target)
        self._init_states(x_input.size(0), mode=init_mode)
        self.x_states[-1].copy_(target)

        self.relax_x(x_input, target=target, n_steps=n_x_steps, lr_x=lr_x, method=x_update)
        self.update_weights(x_input, target=target, n_steps=1, lr_w=lr_w)

        return float(self.energy(x_input, target=target).detach().cpu().item())

    def run_training_loop(
        self,
        x_input,
        target,
        *,
        n_rounds=100,
        x_update="mean",
        n_x_steps=100,
        lr_x=0.01,
        lr_w=1e-3,
        init_mode="randn",
        print_every=1,
    ):
        history = []
        for i in range(n_rounds):
            energy = self.train_step(
                x_input,
                target,
                x_update=x_update,
                n_x_steps=n_x_steps,
                lr_x=lr_x,
                lr_w=lr_w,
                init_mode=init_mode,
            )
            history.append(energy)
            if print_every > 0 and ((i % print_every) == 0 or i == n_rounds - 1):
                print(f"Round {i}: energy={energy:.6f}")
        return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--n_rounds", type=int, default=100)
    parser.add_argument("--x_update", type=str, choices=["mean", "energy"], default="mean")
    parser.add_argument("--n_x_steps", type=int, default=50)
    parser.add_argument("--lr_x", type=float, default=0.01)
    parser.add_argument("--lr_w", type=float, default=0.001)
    parser.add_argument("--init_mode", type=str, choices=["randn", "zeros"], default="randn")
    parser.add_argument("--print_every", type=int, default=1)
    args = parser.parse_args()

    run_device = resolve_device(args.device)
    print(f"Using device: {run_device}")

    model = ThreeQModel(
        input_dim=2,
        hidden_sizes=[2, 2],
        output_dim=2,
        seed=42,
        device=run_device,
    )

    x = torch.tensor([[1.0, 1.0]])
    y = torch.tensor([[2.0, 2.0]])

    pred = model.inference(
        x,
        x_update=args.x_update,
        n_x_steps=args.n_x_steps,
        n_w_steps=0,
        init_mode=args.init_mode,
    )
    print("prediction before train:", pred)

    history = model.run_training_loop(
        x,
        y,
        n_rounds=args.n_rounds,
        x_update=args.x_update,
        n_x_steps=args.n_x_steps,
        lr_x=args.lr_x,
        lr_w=args.lr_w,
        init_mode=args.init_mode,
        print_every=max(args.print_every, 1),
    )
    print("final train energy:", history[-1])
