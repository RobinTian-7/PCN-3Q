import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

# TODO 做一下batch的版本，研究一下怎么用batch的版本处理MINIST数据集。
# 感觉需要先补充上bais的部分和activation的部分

class PCN(nn.Module):
    def __init__(self, size, activation="ReLU", device="cpu", seed = 42):
        super().__init__()
        self.sizes = size # 各层神经元数量列表
        self.L = len(size) - 1  # 网络层数,在这里也是权重矩阵和bais向量的数量
        self.device = device

        self.W = []
        self.X = []
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        torch.manual_seed(seed)
        for l in range(self.L):
            matrix_size = (size[l], size[l+1])
            bais_size = (size[l+1])
            self.W.append(nn.Parameter(torch.randn(matrix_size, device=self.device) * 0.1))
            self.b.append(nn.Parameter(torch.zeros(bais_size, device=self.device)))
        
        self.optim_weights = torch.optim.Adam(self.parameters(), lr=0.01)

    
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "ReLU":
            self.activation = torch.relu
        else:
            raise ValueError("暂时只推荐用 'tanh' or 'ReLU'")
        
        return
        
    def energy(self):
        """
        计算当前网络的能量值
        """
        e = 0.0
        for l in range(self.L):
            if l == 0:
                x = self.input
            else:    
                x = self.X[l-1]
            w = self.W[l]
            b = self.b[l]
            xhat = torch.matmul(x, w)
            if l == self.L - 1:
                v = xhat
            else:
                v = self.activation(xhat + b)

            e += F.mse_loss(v, self.X[l], reduction='mean')
        return e

    def print_energy(self, e, *, phase="", step=None):
        """
        打印 energy（标量）。传入已经算好的 e，避免重复前向计算。
        """
        val = float(e.detach().cpu().item())
        if phase and step is not None:
            print(f"[{phase}] step={step} energy={val:.6f}")
        elif phase:
            print(f"[{phase}] energy={val:.6f}")
        elif step is not None:
            print(f"step={step} energy={val:.6f}")
        else:
            print(f"energy={val:.6f}")



    def inference(self, x_input, T_infer=20, lr=0.01):
        self.input = x_input.to(self.device)
        if self.input.dim() == 1:
            self.input = self.input.unsqueeze(0)

        self.X = []
        for i in range(self.L):
            x = torch.randn(
                (self.input.size(0), self.sizes[i+1]),
                requires_grad=True,
                device=self.device,
            )
            self.X.append(x)
        # prediction
        optim_x = torch.optim.Adam(self.X, lr=lr)
        for i_infer in range(T_infer):
            optim_x.zero_grad()
            e = self.energy()
            e.backward()
            optim_x.step()
        
        return self.X[-1]
    

    def train_step(self, x_input, target, lr=0.01, T_infer = 20, T_train = 20):
        for i in range(T_train):
            # weights update
            x_n = target.to(self.device)
            self.X[-1] = x_n
            

            for i_train in range(T_infer):
                    self.optim_x.zero_grad()
                    e = self.energy()
                    e.backward()
                    self.optim_x.step()

            self.optim_weights.zero_grad()
            e = self.energy()
            #self.print_energy(e, phase="train-x", step=iter)
            e.backward()
            self.optim_weights.step()

            return e.item()


    def train_loop(self, dataloader, loss_fn, epochs, lr=0.01, T_infer=20, T_train=20):
        for epoch in range(epochs):
            running_loss = 0.0

            for batch, (X, y) in enumerate(dataloader):
                B = X.size(0)
                X = X.to(self.device).view(B, -1)
                y = y.to(self.device)

                pred = self.inference(x_input=X, T_infer=T_infer, lr=lr)  # pred: [B, 10]

                loss = loss_fn(pred, y)
                running_loss += loss.item()

                y_onehot = torch.nn.functional.one_hot(y, num_classes=self.sizes[-1]).float()
                self.optim_x = torch.optim.Adam(self.X[:-1],lr=lr)
                self.train_step(x_input=X, target=y_onehot, lr=lr, T_infer=T_infer, T_train=T_train)

                if batch % 10 == 0:
                    print(f"Epoch {epoch+1}, Batch {batch}, Loss: {running_loss / (batch + 1):.6f}")


    def test_loop(self, dataloader, loss_fn, T_infer=100, lr=0.01):
        self.eval()
        total_loss = 0.0
        correct = 0
        total = len(dataloader.dataset)


        for X, y in dataloader:
                B = X.size(0)
                X = X.to(self.device).view(B, -1)
                y = y.to(self.device)

                pred = self.inference(x_input=X, T_infer=T_infer, lr=lr)  # pred: [B, 10]
                loss = loss_fn(pred, y)

                total_loss += loss

                correct += (pred.argmax(1) == y).type(torch.float).sum().item()



        avg_loss = total_loss / max(total, 1)
        acc = correct / max(total, 1)
        print(f"Test: loss={avg_loss:.6f}, acc={acc*100:.2f}% ({correct}/{total})")


    def train_pcn(self, x_input, target, loops, T_infer=100, T_train = 100, lr=0.01, delta=1e-3):
        self.input = x_input.to(self.device)
        for i in range(self.L):
                x = torch.randn((1, self.sizes[i+1]), requires_grad=True, device=self.device)
                self.X.append(x)

        for iter in range(loops):
            
            # prediction
            optim_x = torch.optim.SGD(self.X, lr=lr)
            for i_infer in range(T_infer):
                optim_x.zero_grad()
                e = self.energy()
                e.backward()
                optim_x.step()

            output = self.X[-1]
            """print("=============X_LIST============")
            print(list(self.X))
            """
            

            # weights update
            x_n = target.to(self.device)
            self.X[-1] = x_n
            optim_x = torch.optim.SGD(self.X[:-1],lr=lr)

            for i_train in range(T_train):
                optim_x.zero_grad()
                e = self.energy(target=x_n)
                e.backward()
                optim_x.step()

            self.optim_weights.zero_grad()
            e = self.energy(target=x_n)
            if e <= delta:
                break
            self.print_energy(e, phase="train-x", step=iter)
            e.backward()
            self.optim_weights.step()

    # 所以说在机器学习的训练过程中不是一直对一个训练数据不停做训练循环，而是不断地对不同数据进行单次的训练？
    # 我发现在开始训练前，我需要自己初始化每一层神经网络有几个节点，这怎么初始话。凭直觉吗？还是说有一些经验法则？
    # 这里面loss函数应该用哪个？我参考了闫杰兄的代码，用的energy，但是为什么是用下次infer时候和target的mse作为energy呢？感觉有点像是把infer的过程当成了一个优化问题，在这个优化问题中，目标是让infer的结果和target尽可能接近，所以energy就用mse了。
    # 是整个网络的energy还是target和predict的mse？？？
    # 能不能每次不初始化X，而是直接用上次训练的结果作为下一次训练的初始值？感觉这样可能会更快收敛一些。

if __name__ == "__main__":

    if not torch.backends.mps.is_available():
        if not torch.backends.mps.is_built():
            print("MPS not available because the current PyTorch install was not "
              "built with MPS enabled.")
        else:
            print("MPS not available because the current MacOS version is not 12.3+ "
              "and/or you do not have an MPS-enabled device on this machine.")

    else:
        mps_device = torch.device("mps")

    model = PCN(size = [28 * 28, 512 , 512, 10, 10], activation="ReLU", device=mps_device)
    training_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=ToTensor()
    )

    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=ToTensor()
    )

    train_dataloader = DataLoader(training_data, batch_size=64)
    test_dataloader = DataLoader(test_data, batch_size=64)

    loss_fn = nn.CrossEntropyLoss()

    model.train_loop(train_dataloader, loss_fn, epochs=1, lr=0.01, T_infer=100, T_train = 100)
    model.test_loop(test_dataloader, loss_fn, T_infer=100, lr=0.01)
