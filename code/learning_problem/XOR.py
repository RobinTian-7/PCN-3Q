import torch
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader



class XOR(nn.Module):
    """
    输入只能是（-1，-1），（-1，1），（1，-1），（1，1）四种组合中的一种，输出是二者的XOR的结果，因为中层的隐藏神经元加了个relu输出是0或者1，也就是：
    输入      输出
    (-1, -1)   0
    (-1,  1)   1
    ( 1, -1)   1
    ( 1,  1)   0
    """

    def __init__(self, hidden_size=4,device="cpu", seed=43):
        super().__init__()
        self.device = device
        self.seed = seed
        torch.manual_seed(seed)

        self.hidden_size = hidden_size

        self.net = nn.Sequential(
            nn.Linear(2, hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        self.w1_history = []

    def forward(self, X): # x:(B, 2)
        return self.net(X)
    
    def train_loop(self, X, y, epochs=1000, lr=0.01, record_every=1):
        optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.w1_history = []

        first_layer = self.net[0]
        self.w1_history.append(first_layer.weight.detach().cpu().clone())

        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.forward(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % record_every == 0:
                self.w1_history.append(first_layer.weight.detach().cpu().clone())

            if (epoch+1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    
    def test(self, X):
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(X))
            pred = (probs > 0.50001).float()
            print("probs:\n", probs)
            print("pred:\n", pred)
    
    def plot_w1_trajectories(self, save_path="xor_w1_trajectories.png", arrow_every=50):
        if len(self.w1_history) < 2:
            raise ValueError("No weight history. Run train_loop(..., record_every=...) first.")

        history = torch.stack(self.w1_history).numpy()  # (T, hidden_size, 2)
        t_steps, hidden_size, _ = history.shape

        fig, ax = plt.subplots(figsize=(8, 8))
        cmap = plt.get_cmap("tab10", hidden_size)

        for i in range(hidden_size):
            traj = history[:, i, :]  # (T, 2)
            x = traj[:, 0]
            y = traj[:, 1]
            color = cmap(i)

            ax.plot(x, y, color=color, linewidth=1.8, alpha=0.85)
            ax.scatter(x[0], y[0], color=color, marker="o", s=28)
            ax.scatter(x[-1], y[-1], color=color, marker="X", s=50)
            ax.text(x[0], y[0], f"w{i}_start", color=color, fontsize=8)
            ax.text(x[-1], y[-1], f"w{i}_end", color=color, fontsize=8)

            step = max(1, arrow_every)
            for t in range(0, t_steps - 1, step):
                dx = x[t + 1] - x[t]
                dy = y[t + 1] - y[t]
                ax.arrow(
                    x[t], y[t], dx, dy,
                    color=color, alpha=0.35,
                    head_width=0.02, head_length=0.03,
                    length_includes_head=True
                )

        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        # Fix coordinate system: corners at (+/-1, +/-1) and center at 0.
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])
        ax.set_xlabel("w[:, 0] (input x1)")
        ax.set_ylabel("w[:, 1] (input x2)")
        ax.set_title("Trajectories of input->hidden weight vectors")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(save_path, dpi=180)
        plt.close(fig)
        print(f"Saved trajectory plot to: {save_path}")


X = torch.tensor([[-1.0, -1.0],
                  [-1.0,  1.0],
                  [ 1.0, -1.0],
                  [ 1.0,  1.0]])
y = torch.tensor([[0.0], 
                  [1.0], 
                  [1.0], 
                  [0.0]])

model= XOR(hidden_size=8)
model.train_loop(X, y, epochs=10000, lr=0.01, record_every=1)
model.test(X)
model.plot_w1_trajectories(save_path="xor_w1_trajectories.png", arrow_every=80)
