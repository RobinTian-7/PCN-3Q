import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

class ThreeQ(nn.Module):

    def __init__(self, size, device="cpu", seed = 43, inference_type="energy", use_bias=False, init_scale=0.5):
        super().__init__()
        self.sizes = size # 各层神经元数量列表
        self.length = len(size)
        self.L = len(size) - 1  # 网络层数,在这里也是权重矩阵和bais向量的数量
        self.device = device
        self.use_bias = use_bias
        self.init_scale = init_scale

        self.W_f = nn.ParameterList()
        self.W_b = nn.ParameterList()
        self.b_f = nn.ParameterList()
        self.b_b = nn.ParameterList()
        torch.manual_seed(seed)

        for l in range(self.L):
            foward_matrix_size = (size[l], size[l+1])
            backward_matrix_size = (size[l+1], size[l])
            self.W_f.append(nn.Parameter(torch.randn(foward_matrix_size, device=self.device) * self.init_scale))
            self.W_b.append(nn.Parameter(torch.randn(backward_matrix_size, device=self.device) * self.init_scale))
            if self.use_bias:
                self.b_f.append(nn.Parameter(torch.zeros(size[l+1], device=self.device)))
                self.b_b.append(nn.Parameter(torch.zeros(size[l], device=self.device)))
        
        self.optim_weights = torch.optim.SGD(self.parameters(), lr=0.01)

        self.inference_type = inference_type

        self.VF = [torch.zeros(size[i]) for i in range(len(size))]
        self.VB = [torch.zeros(size[i]) for i in range(len(size))]

        return

    def _apply_fwd_bias(self, x, l):
        return x + self.b_f[l] if self.use_bias else x

    def _apply_bwd_bias(self, x, l):
        return x + self.b_b[l] if self.use_bias else x

    def _state_at_layer(self, l):
        return self.input if l == 0 else self.X[l - 1]

    @staticmethod
    def _tensor_brief(tensor, max_elems=8):
        if tensor is None:
            return "-"
        t_cpu = tensor.detach().float().cpu().reshape(-1)
        shown = t_cpu[:max_elems].tolist()
        values = ", ".join(f"{v:.4g}" for v in shown)
        suffix = ", ..." if t_cpu.numel() > max_elems else ""
        return f"[{values}{suffix}]"

    @staticmethod
    def _pred_target_mse(pred, target):
        if target.dim() == 1:
            target = target.unsqueeze(0)
        return float(F.mse_loss(pred, target).detach().cpu().item())

    def _init_hidden_states(self, batch_size, init_mode="random"):
        self.X = []
        for i in range(self.L):
            shape = (batch_size, self.sizes[i + 1])
            if init_mode == "zero":
                x = torch.zeros(shape, requires_grad=True, device=self.device)
            elif init_mode == "random":
                x = torch.randn(shape, requires_grad=True, device=self.device)
            else:
                raise ValueError(f"Unsupported init_mode: {init_mode}")
            self.X.append(x)

    @torch.no_grad()
    def _print_layer_state_table(self, step):
        self.v_update()
        print(f"Step {step} layer states:")
        print("| Layer | X | VF | VB | (VF+VB)/2 |")
        print("| --- | --- | --- | --- | --- |")
        for l in range(self.length):
            x_l = self.input if l == 0 else self.X[l - 1]
            vf_l = self.VF[l]
            vb_l = self.VB[l]
            avg_l = 0.5 * (vf_l + vb_l)
            print(
                f"| {l} | {self._tensor_brief(x_l)} | {self._tensor_brief(vf_l)} | {self._tensor_brief(vb_l)} | {self._tensor_brief(avg_l)} |"
            )

    @torch.no_grad()
    def snapshot_metrics(self):
        energy = float(self.energy().detach().cpu().item())
        w_bf_identity_errs = []
        for l in range(self.L):
            prod = torch.matmul(self.W_b[l].detach(), self.W_f[l].detach())
            ident = torch.eye(prod.size(0), prod.size(1), device=prod.device, dtype=prod.dtype)
            # MPS does not implement SVD-based matrix 2-norm yet; compute this metric on CPU.
            err_cpu = (prod - ident).float().cpu()
            w_bf_identity_errs.append(float(torch.linalg.matrix_norm(err_cpu, ord=2).item()))
        return energy, w_bf_identity_errs

    @staticmethod
    def save_training_trends(history, save_path, *, title=None):
        import sys
        import matplotlib

        if "matplotlib.pyplot" not in sys.modules:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not history or not history.get("step"):
            raise ValueError("Empty history: nothing to plot.")

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        steps = np.asarray(history["step"], dtype=int)
        energies = np.asarray(history["energy"], dtype=float)
        w_bf = np.asarray(history["w_bf_identity_errs"], dtype=float)

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        axes[0].plot(steps, energies, label="energy")
        axes[0].set_ylabel("Energy")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best")

        for l in range(w_bf.shape[1]):
            axes[1].plot(steps, w_bf[:, l], label=f"||W_b[{l}] @ W_f[{l}] - I||2")
        axes[1].set_ylabel("||W_b @ W_f - I||2")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best", ncol=2, fontsize=9)
        axes[1].set_xlabel("Train step")

        if title:
            fig.suptitle(title)

        fig.tight_layout()
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
    '''
    def energy(self, detach=False):
        e = 0.0
        v_1b = self._apply_bwd_bias(torch.matmul(self.X[0], self.W_b[0]), 0)
        if detach:
            v_1b.detach_()
        e += F.mse_loss(v_1b, self.input)
        for l in range(self.L):

            x_f = self.input if l == 0 else self.X[l-1]
            
            v_f = self._apply_fwd_bias(torch.matmul(x_f, self.W_f[l]), l)
            if detach:
                v_f.detach_()
            e += F.mse_loss(v_f, self.X[l])

            if l < self.L - 1:
                v_b = self._apply_bwd_bias(torch.matmul(self.X[l+1], self.W_b[l+1]), l + 1)
                if detach:
                    v_b.detach_()
                e += F.mse_loss(v_b, self.X[l])
        
        return e
    '''

    
    
    def v_update(self):
        last = self.length - 1
        for l in range(self.length):
            if l == 0:
                self.VF[l] = self.input
            else:
                x_prev = self._state_at_layer(l - 1)
                self.VF[l] = self._apply_fwd_bias(torch.matmul(x_prev, self.W_f[l - 1]), l - 1)

            if l < last:
                x_next = self._state_at_layer(l + 1)
                self.VB[l] = self._apply_bwd_bias(torch.matmul(x_next, self.W_b[l]), l)
            else:
                self.VB[l] = self.target if hasattr(self, "target") else self.VF[l]

    def energy(self, detach=False):
        e = 0.0
        self.v_update()
        last = self.length - 1
        for l in range(self.length):
            x_l = self._state_at_layer(l)

            if l > 0:
                v_f = self.VF[l].detach() if detach else self.VF[l]
                e += F.mse_loss(v_f, x_l)

            if l < last:
                v_b = self.VB[l].detach() if detach else self.VB[l]
                e += F.mse_loss(v_b, x_l)
        return e
    
    def mean_update(self, condition):
        self.v_update()

        for l in range(1, self.length - 1):
            self.X[l - 1] = 0.5 * (self.VF[l] + self.VB[l])

        if condition == "predicting":
            self.X[-1] = self.VF[-1]
        elif condition in ("trianning", "training"):
            if hasattr(self, "target"):
                self.X[-1] = self.target
        self.v_update()

    def energy_update(self, condition, infer_lr):
        self.v_update()
        for i in range(1, self.length):
            x = self._state_at_layer(i)
            grad = self.VF[i] + self.VB[i] - 2 * x
            x.data += infer_lr * grad.data
        if condition in ("trianning", "training") and hasattr(self, "target"):
            self.X[-1].data.copy_(self.target.data)

    def hidden_layer_update(self, T_x=20, delta=1e-10, printing = False, condition="predicting", infer_lr=0.01):
        if printing:
            print("====Starting hidden layer updates====")
        #对hidden layers 进行更新
        last_energy = float('inf')
        if self.inference_type == "energy":
            for x_infer in range(T_x):
                self.energy_update(condition, infer_lr=infer_lr)
        elif self.inference_type == "mean":
            with torch.no_grad():
                for x_infer in range(T_x):
                    self.mean_update(condition)
            self.X = [x.detach().requires_grad_() for x in self.X]
        else:
            raise ValueError(f"Unsupported inference type: {self.inference_type}")
        
    def weight_update(self, T_w=200, delta=1e-10, printing = False, weight_lr=0.01):
        if printing:
            print("====Starting weight updates====")
        #inference阶段的对权重更新
        last_energy = float('inf')
        for param_group in self.optim_weights.param_groups:
            param_group["lr"] = weight_lr
        for w_infer in range(T_w):
            self.optim_weights.zero_grad()
            e = self.energy(detach=False)
            e.backward()
            '''
            if abs(e.item() - last_energy) < delta:
                break
            '''
            self.optim_weights.step()
            last_energy = e.item()
            if printing and ((w_infer % 10) == 0 or w_infer == T_w - 1):
                print(f"Weight update step {w_infer}: energy = {e.item()}")
      
    def inference(
        self,
        x_input,
        T_x=100,
        T_w=100,
        infer_lr=0.01,
        weight_lr=0.01,
        delta=1e-4,
        print_hidden_updates=False,
        print_weight_updates=False,
        update_weights=True,
        init_mode="random",
    ): 
        self.input = x_input.to(self.device)
        if hasattr(self, "target"):
            del self.target
        if self.input.dim() == 1:
            self.input = self.input.unsqueeze(0)
        
        # 初始化 hidden layers
        self._init_hidden_states(self.input.size(0), init_mode=init_mode)
        self.optim_x = torch.optim.SGD(self.X, lr=infer_lr)
        # 、prediction 更新hidden layer和weights从而最小化energy
        self.hidden_layer_update(T_x=T_x, printing=print_hidden_updates, condition="predicting", infer_lr=infer_lr)
        if update_weights and T_w > 0:
            self.weight_update(T_w=T_w, delta=delta, printing=print_weight_updates, weight_lr=weight_lr)

        return self.X[-1]
    
    def train_step(
        self,
        x_input,
        target,
        infer_lr=0.01,
        weight_lr=0.01,
        T_infer=20,
        T_weight_update=1,
        print_hidden_updates=False,
        print_weight_updates=False,
    ):
        self.input = x_input.to(self.device)
        if self.input.dim() == 1:
            self.input = self.input.unsqueeze(0)
        self.target = target.to(self.device)
        if self.target.dim() == 1:
            self.target = self.target.unsqueeze(0)
        self._init_hidden_states(self.input.size(0), init_mode="zero")
        with torch.no_grad():
            self.X[-1].copy_(self.target)
        self.optim_x = torch.optim.SGD(self.X[:-1],lr=infer_lr)
        
        self.hidden_layer_update(T_x=T_infer, printing=print_hidden_updates, condition="trianning", infer_lr=infer_lr) #进行一轮hidden layer更新
        self.weight_update(T_w=T_weight_update, printing=print_weight_updates, weight_lr=weight_lr) #进行权重更新

    def runnning(
        self,
        x_input,
        target,
        infer_lr=0.01,
        weight_lr=0.01,
        T_infer=100,
        T_train=100,
        T_weight_update=200,
        print_hidden_updates=False,
        print_weight_updates=False,
        *,
        save_plot_path=None,
        plot_title=None,
        track_every=1,
    ):
        history = None
        if save_plot_path is not None:
            history = {"step": [], "energy": [], "w_bf_identity_errs": [], "pred_target_mse": []}

        for i in range(T_train):
            self.train_step(
                x_input,
                target,
                infer_lr=infer_lr,
                weight_lr=weight_lr,
                T_infer=T_infer,
                T_weight_update=T_weight_update,
                print_hidden_updates=print_hidden_updates,
                print_weight_updates=print_weight_updates,
            )
            pred = self.inference(
                x_input,
                T_x=T_infer,
                T_w=0,
                infer_lr=infer_lr,
                weight_lr=weight_lr,
                print_hidden_updates=False,
                print_weight_updates=False,
                update_weights=False,
                init_mode="zero",
            )
            with torch.no_grad():
                e = self.energy(detach=False)
                target_on_device = target.to(self.device)
                pred_mse = self._pred_target_mse(pred, target_on_device)
            if (i % track_every) == 0 or i == T_train - 1:
                print(f"Step {i} final: energy = {e.item()}, pred-target mse = {pred_mse}")
            #self._print_layer_state_table(i)

            if history is not None and ((i % track_every) == 0 or i == T_train - 1):
                e, w_bf_identity_errs = self.snapshot_metrics()
                history["step"].append(i)
                history["energy"].append(e)
                history["w_bf_identity_errs"].append(w_bf_identity_errs)
                history["pred_target_mse"].append(pred_mse)

        print("Training completed.")
        print(f"Final foward weights: {[w for w in self.W_f]}")
        print(f"Final backward weights: {[w for w in self.W_b]}")
        print(f"Final hidden states : {[x for x in self.X]}")
        print(f"Final biases : {[b for b in self.b_f]}")

        if history is not None:
            self.save_training_trends(
                history,
                save_plot_path,
                title=plot_title
                or f"ThreeQ training trends (T_train={T_train}, T_infer={T_infer}, infer_lr={infer_lr}, weight_lr={weight_lr})",
            )
            return history
        
        

        return None
    
if __name__ == "__main__":
    import argparse

    mps_device = torch.device("cpu")
    if not torch.backends.mps.is_available():
        if not torch.backends.mps.is_built():
            print("MPS not available because the current PyTorch install was not "
              "built with MPS enabled.")
        else:
            print("MPS not available because the current MacOS version is not 12.3+ "
              "and/or you do not have an MPS-enabled device on this machine.")

    else:
        mps_device = torch.device("mps")

    parser = argparse.ArgumentParser()
    parser.add_argument("--save_plot_path", type=str, default=None)
    parser.add_argument("--track_every", type=int, default=1)
    parser.add_argument("--T_train", type=int, default=200)
    parser.add_argument("--T_infer", type=int, default=500)
    parser.add_argument("--T_weight_update", type=int, default=200)
    parser.add_argument("--infer_lr", type=float, default=0.01)
    parser.add_argument("--weight_lr", type=float, default=0.01)
    parser.add_argument("--inference_type", type=str, choices=["energy", "mean"], default="energy")
    parser.add_argument("--use_bias", action="store_true")
    parser.add_argument("--init_scale", type=float, default=0.5)
    parser.add_argument("--print_hidden_updates", action="store_true")
    parser.add_argument("--print_weight_updates", action="store_true")
    args = parser.parse_args()

    size = [2, 2, 2, 2]
    model = ThreeQ(
        size,
        inference_type=args.inference_type,
        device=mps_device,
        use_bias=args.use_bias,
        init_scale=args.init_scale,
    )
    x_input = torch.tensor([1.0, 1.0])
    target = torch.tensor([[2.0, 2.0]])
    model.runnning(
        x_input,
        target,
        infer_lr=args.infer_lr,
        weight_lr=args.weight_lr,
        T_infer=args.T_infer,
        T_train=args.T_train,
        T_weight_update=args.T_weight_update,
        print_hidden_updates=args.print_hidden_updates,
        print_weight_updates=args.print_weight_updates,
        save_plot_path=args.save_plot_path,
        track_every=max(args.track_every, 1),
    )
    
    
