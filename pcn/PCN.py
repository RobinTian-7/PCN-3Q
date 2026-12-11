import seaborn as sns
import matplotlib.pyplot as plt
import imageio
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

def get_dw(pre:torch.Tensor, post:torch.Tensor)->torch.Tensor:
    return torch.bmm(pre.unsqueeze(2), post.unsqueeze(1)).mean(dim=0).t()

class PCN(nn.Module):
    def __init__(
            self,
            dims,
            *,
            batch_size=64,
            device="cpu",
            seed = 42,
            x_lr = 0.01,
            w_lr = 0.01,
            num_inference_iterations = 100,
            ):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims should contain at least [input_dim, output_dim].")
        self.dims = list(dims)
        self.num_layers = len(dims)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.x_lr = float(x_lr)
        self.w_lr = float(w_lr)

        self.num_inference_iterations = int(num_inference_iterations)

        torch.manual_seed(seed)

        self.forward_layers = nn.ModuleList(
            [
                nn.Linear(self.dims[l], self.dims[l + 1], bias=False)
                for l in range(self.num_layers - 1)
            ]
        )
        self.to(self.device)

        self.xs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.es = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]

    def _ensure_batch_size(self, x:torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if x.dim()==1:
            x = x.unsqueeze(0)
        return x
    
    def _ensure_capacity(self, batch_size:int):
        if batch_size == self.batch_size:
            return
        self.batch_size = batch_size
        self.xs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.vs = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
        self.es = [torch.zeros(self.batch_size, d, device=self.device) for d in self.dims]
    
    def get_ls(self, is_include_last_layer:bool, is_include_input_layer:bool):
        ls = list(range(1,self.num_layers - 1))
        if is_include_last_layer:
            ls.append(self.num_layers - 1)
        if is_include_input_layer:
            ls = [0] + ls
        return ls
    
    @torch.no_grad()
    def init_forward(self):
        for l in range(self.num_layers - 1):
            self.vs[l+1] = self.forward_layers[l](self.xs[l])
            self.xs[l+1] = self.vs[l+1].clone()
    
    @torch.no_grad()
    def reset_xs(self):
        for l in range (self.num_layers):
            self.xs[l].zero_()
    
    @torch.no_grad()
    def update_vs(self):
        for l in range(self.num_layers - 1):
            self.vs[l+1] = self.forward_layers[l](self.xs[l])
            self.es[l+1] = self.xs[l+1] - self.vs[l+1]

    @torch.no_grad()
    def update_x(self, l):
        v = self.vs[l]
        x = self.xs[l]
        e = x - v

        if l < self.num_layers - 1:
            e_hat = self.xs[l+1] - self.vs[l+1]
            w = self.forward_layers[l].weight
            top_down = e_hat @ w
        else:
            top_down = 0.0

        new_x = x - self.x_lr * (e - top_down)
        self.xs[l] = new_x
    
    @torch.no_grad()
    def update_xs(self, ls=None, is_include_last_layer=False, is_include_input_layer=False):
        if ls is None:
            ls = self.get_ls(
                is_include_input_layer=is_include_input_layer,
                is_include_last_layer=is_include_last_layer,
            )
        
        for l in ls:
            self.update_x(l=l)

    @torch.no_grad()
    def mse(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.mean((a - b) ** 2).item())
    
    @torch.no_grad()
    def _update_w(self, w: torch.Tensor, pre: torch.Tensor, post: torch.Tensor, w_lr: float):
        dw = get_dw(pre, post)
        w.add_(dw * w_lr)
        return dw
    
    @torch.no_grad()
    def update_ws(self):
        for l in range(self.num_layers - 1):
            w = self.forward_layers[l].weight
            pre = self.xs[l]
            post_x = self.xs[l+1]
            post_v = self.vs[l+1]

            post_e = post_x - post_v

            self._update_w(w=w, pre=pre, post=post_e, w_lr=self.w_lr)

    @torch.no_grad()
    def predict(self, input:torch.Tensor):
        inputs = self._ensure_batch_size(input)
        self._ensure_capacity(inputs.size(0))
        self.reset_xs()
        self.xs[0].copy_(inputs)

        for _ in range(self.num_inference_iterations):
            self.update_vs()
            self.update_xs(is_include_input_layer=False, is_include_last_layer=True)

        self.init_forward()

        return self.xs[-1].clone()
    
    def learn(self, input:torch.Tensor, target:torch.Tensor):
        inputs = self._ensure_batch_size(input)
        targets = self._ensure_batch_size(target)
        self._ensure_capacity(inputs.size(0))

        self.reset_xs()
        self.xs[0].copy_(inputs)

        self.init_forward()

        self.xs[-1].copy_(targets)

        for _ in range(self.num_inference_iterations):
            self.update_vs()
            self.update_xs(is_include_input_layer=False, is_include_last_layer=False)


        self.update_vs()
        self.update_ws()

    @torch.no_grad()
    def print_state(self):
        for i in range(self.num_layers):
            print(f"xs[{i}]: {self.xs[i].detach().cpu().numpy()}, vs[{i}]: {self.vs[i].detach().cpu().numpy()}")

def build_linear_datasets(train_size: int, test_size: int, seed: int,
                          input_dim: int = 2, output_dim: int = 2, noise_std: float = 0.1):
    """生成 y = Wx + b + noise 的简单线性数据集。"""
    rng = np.random.default_rng(seed)

    W_true = rng.standard_normal((output_dim, input_dim))
    b_true = rng.standard_normal(output_dim) * 0.5

    total = train_size + test_size
    X = rng.standard_normal((total, input_dim))
    Y = X @ W_true.T + b_true + rng.standard_normal((total, output_dim)) * noise_std

    x_train, x_test = X[:train_size], X[train_size:]
    y_train, y_test = Y[:train_size], Y[train_size:]

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    return train_dataset, test_dataset, input_dim, output_dim

def build_california_housing_datasets(train_size: int, test_size: int, seed: int, data_home=None):
    try:
        from sklearn.datasets import fetch_california_housing
    except ImportError as e:
        raise RuntimeError(
            "Missing dependency: scikit-learn is required for California Housing dataset."
        ) from e

    if data_home is None:
        repo_root = Path(__file__).resolve().parents[1]
        data_home = str(repo_root / "data" / "sklearn")

    X, y = fetch_california_housing(data_home=data_home, return_X_y=True, as_frame=False)
    y = y.reshape(-1, 1)

    total_size = train_size + test_size
    if total_size > len(X):
        raise ValueError(
            f"Requested train+test size={total_size}, but California Housing only has {len(X)} samples."
        )

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[:total_size]
    x_sel = X[idx]
    y_sel = y[idx]

    x_train = x_sel[:train_size]
    y_train = y_sel[:train_size]
    x_test = x_sel[train_size:]
    y_test = y_sel[train_size:]

    # Normalize by train statistics for stabler regression training.
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_std = x_train.std(axis=0, keepdims=True) + 1e-8
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True) + 1e-8

    x_train = (x_train - x_mean) / x_std
    y_train = (y_train - y_mean) / y_std
    x_test = (x_test - x_mean) / x_std
    y_test = (y_test - y_mean) / y_std

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    return train_dataset, test_dataset, x_train.shape[1], y_train.shape[1]

def run_demo(args):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    print(f"Using device: {device}")
    model = PCN(
        dims=args.dims,
        batch_size=1,
        device=device,
        seed=args.seed,
        x_lr=args.x_lr,
        w_lr=args.w_lr,
        num_inference_iterations=args.num_inference_iterations,
    )

    x = torch.ones(1, args.dims[0], device=device)
    y = torch.ones(1, args.dims[-1], device=device) * 2.0

    pred_before = model.predict(x)
    print(f"Before learn: pred={pred_before.detach().cpu().numpy()}, mse={model.mse(pred_before, y):.6f}")

    for i in range(args.rounds):
        print(f"\n=== Round {i} ===")
        if (i % args.print_every) == 0 or i == args.rounds - 1:
            model.print_state()
        model.learn(x, y)
        if (i % args.print_every) == 0 or i == args.rounds - 1:
            pred = model.predict(x)
            print(
                f"Round {i}: pred={pred.detach().cpu().numpy()}, mse={model.mse(pred, y):.6f}"
            )
            model.print_state()

    print("Final hidden states:")
    for i, xi in enumerate(model.xs):
        print(f"  x[{i}] = {xi.detach().cpu().numpy()}")


@torch.no_grad()
def train_one_epoch(loader, model):
    loss = 0.0
    total = 0.0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(model.device)
        y = y.to(model.device)
        pred = model.predict(x)
        model.learn(x, y)
        
        loss += model.mse(pred, y)
        total += 1
    return loss / total

@torch.no_grad()
def evaluate(loader, model):
    loss = 0
    total = 0
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(model.device)
        y = y.to(model.device)
        pred = model.predict(x)
        
        loss += model.mse(pred, y)
        total += 1
    return loss / total

@torch.no_grad()
def train_epoch(args, train_dataset, test_dataset):
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")
    print(f"Using device: {device}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = PCN(
        dims=args.dims,
        batch_size=args.batch_size,
        device=device,
        seed = args.seed,
        x_lr = args.x_lr,
        w_lr = args.w_lr,
        num_inference_iterations = args.num_inference_iterations
    )

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(train_loader, model)
        val_loss = evaluate(test_loader, model)

        print(f"Epoch {epoch:02d} | "
          f"train loss {train_loss:.4f} | "
          f"val loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
            }, "best.ckpt")
            print("  saved best.ckpt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predictive-dendrite style ThreeQ demo.")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "demo"],
                        help="'train' to run full training, 'demo' to run single-sample rounds")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=30,
                        help="Number of learn rounds in demo mode")
    parser.add_argument("--print_every", type=int, default=5,
                        help="Print state every N rounds in demo mode")
    parser.add_argument("--train_data_size", type=int, default=1000)
    parser.add_argument("--test_data_size", type=int, default=200)
    parser.add_argument("--dims", type=int, nargs="+", default=[8, 16, 1])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--w_lr", type=float, default=0.05)
    parser.add_argument("--x_lr", type=float, default=0.01)
    parser.add_argument("--num_inference_iterations", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--housing_data_home", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="housing",
                        choices=["housing", "linear"],
                        help="Dataset: 'housing' for California Housing, 'linear' for synthetic y=Wx+b+noise")
    parser.add_argument("--noise_std", type=float, default=0.1,
                        help="Noise std for linear dataset")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args)
    else:
        if args.dataset == "linear":
            train_dataset, test_dataset, input_dim, output_dim = build_linear_datasets(
                train_size=args.train_data_size,
                test_size=args.test_data_size,
                seed=args.seed,
                input_dim=args.dims[0],
                output_dim=args.dims[-1],
                noise_std=args.noise_std,
            )
        else:
            train_dataset, test_dataset, input_dim, output_dim = build_california_housing_datasets(
                train_size=args.train_data_size,
                test_size=args.test_data_size,
                seed=args.seed,
                data_home=args.housing_data_home,
            )
        if args.dims[0] != input_dim or args.dims[-1] != output_dim:
            hidden = args.dims[1:-1] if len(args.dims) > 2 else [16]
            args.dims = [input_dim, *hidden, output_dim]
            print(f"Adjusted --dims to match dataset: {args.dims}")

        train_epoch(args, train_dataset, test_dataset)
