# ThreeQ 模型在 XOR 和 Two-Moons 上的训练与可视化教程

更新时间：2026-03-22

这份教程是按你当前仓库里的实现写的，不是泛泛介绍。核心代码在：

- `threeq/ThreeQ_predictive_demo.py`
- `visualization/visualization.py`
- `threeq/baselines/XOR.py`

先说结论：

1. 你这个仓库里的 `ThreeQ` 可以学 `XOR`，但默认参数不一定行，`update_u_with="increment"` 比 `mean` 稳定很多。
2. `two-moons` 比 `XOR` 难，当前实现用 `one-hot` 输出比单标量输出更稳。
3. `threeq/baselines/XOR.py` 是普通神经网络 + SGD 的 XOR 基线，不是 ThreeQ；它适合看“权重轨迹”，但不能直接代表 ThreeQ 的学习行为。

## 1. 先弄清楚这个仓库里的 ThreeQ 在做什么

从 `threeq/ThreeQ_predictive_demo.py` 看，这个模型不是普通的反向传播 MLP，而是一个带前向权重和后向权重的局部学习模型：

- `predict(x)`：自由相，给定输入，只让网络自己松弛，输出预测值。
- `learn(x, y)`：夹紧相，同时给输入和目标，让隐藏层松弛，再按局部规则更新权重。
- `update_ws()`：同时更新前向和后向权重。
- `num_inference_iterations`：每次 `predict/learn` 内部要跑多少轮状态更新。

你可以把它理解成：

1. 先把神经元状态 `x/u` 调整到一个相对一致的状态。
2. 再用局部误差信号更新 `W_f` 和 `W_b`。

这和普通 BP 最大的差别是：训练不是一次 `forward -> backward` 完成，而是有一个“状态推理/松弛”的过程。

## 2. 你在这个仓库里最该关注的参数

最关键的是下面这些：

- `dims`：网络结构，比如 `dims=[2, 8, 1]` 表示 `2 -> 8 -> 1`
- `ws_lr`：权重更新学习率
- `num_inference_iterations`：每个样本的内部推理步数
- `update_u_with`：推荐优先试 `increment`
- `update_xs_scheme`：推荐先用 `all_at_once`
- `is_x_gated_by_u`：建议先保持开启，也就是 `True`
- `batch_size`：这个实现对小 batch 甚至单样本训练更友好

经验上：

- `XOR`：先用浅层、小数据、单样本训练
- `two-moons`：先用标准化输入，再试 one-hot 输出
- 不要一上来就堆很深的网络，当前实现里深网络更容易塌掉

## 3. 一条最稳的实验顺序

建议按这个顺序做，不容易乱：

1. 先跑单个样本的 `manual visualization`，理解 ThreeQ 的能量和权重趋势。
2. 再训练整个 XOR 数据集，确认模型确实能学到非线性分离。
3. 然后上 `two-moons`，先看分类边界，再看测试准确率。

## 4. XOR 为什么适合做第一步

XOR 是最经典的“线性不可分”任务：

- 输入只有 4 个点
- 2 维输入，1 维输出
- 如果模型只能学线性变换，就过不了 XOR

所以它特别适合回答老师的问题：

- ThreeQ 到底能不能学非线性模式？
- 学完之后输出大概是什么样？
- 不同参数下为什么会失败？

## 5. 我在你当前代码上做的本地快测

下面这些不是论文 benchmark，只是为了给你一个可落地的起点。

### XOR 快测

配置：

- `dims=[2, 8, 1]`
- `ws_lr=0.01`
- `num_inference_iterations=100`
- `update_u_with="increment"`
- `update_xs_scheme="all_at_once"`
- `is_x_gated_by_u=True`
- 单样本循环训练，`400` 个 epoch

结果：

- 预测值约为 `[0.0036, 0.7880, 0.7881, 0.0025]`
- 用阈值 `0.5` 判断时，`4/4` 分类正确

说明：

- 这个模型的输出是原始实数，不是 sigmoid 概率，所以预测到 `0.788` 已经足够判为 1。
- 同样的结构如果改成 `update_u_with="mean"`，我本地只有 `75%` 左右，容易只学对一边。

### Two-Moons 快测

数据设置：

- `make_moons(n_samples=400, noise=0.12, random_state=1)`
- `train_test_split(test_size=0.25, stratify=y, random_state=1)`
- `StandardScaler`

较稳配置：

- `dims=[2, 8, 2]`
- `ws_lr=0.003`
- `num_inference_iterations=50`
- `update_u_with="increment"`
- `update_xs_scheme="all_at_once"`
- `batch_size=1`
- `epochs=20`
- 标签用 one-hot，而不是单个 0/1 标量

结果：

- 训练集准确率约 `0.88`
- 测试集准确率约 `0.88`

补充：

- `dims=[2, 16, 2]` 也能到大约 `0.89`
- 更深的 `dims=[2, 16, 8, 2]` 在我这里直接掉到接近随机猜测

所以你交作业时，先用浅层网络把现象跑通，比追求很深的结构更合适。

## 6. XOR 怎么训练

### 6.1 数据

XOR 数据最简单，直接写死就行：

```python
import torch

X = torch.tensor([
    [-1.0, -1.0],
    [-1.0,  1.0],
    [ 1.0, -1.0],
    [ 1.0,  1.0],
], dtype=torch.float32)

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
], dtype=torch.float32)
```

### 6.2 最小可跑训练脚本

把下面代码保存成临时脚本跑，或者直接放进 notebook：

```python
import sys
import torch

sys.path.append("threeq")
from ThreeQ_predictive_demo import ThreeQPredictiveDemo

X = torch.tensor([
    [-1.0, -1.0],
    [-1.0,  1.0],
    [ 1.0, -1.0],
    [ 1.0,  1.0],
], dtype=torch.float32)

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
], dtype=torch.float32)

model = ThreeQPredictiveDemo(
    dims=[2, 8, 1],
    batch_size=1,
    device="cpu",
    seed=1,
    ws_lr=0.01,
    vf_coeff=0.5,
    num_inference_iterations=100,
    num_predict_iterations=1,
    num_learn_iterations=1,
    num_update_ws_iterations_in_predict_iterations=0,
    num_update_ws_iterations_in_learn_iterations=1,
    update_u_with="increment",
    update_xs_scheme="all_at_once",
    is_x_gated_by_u=True,
)

for epoch in range(400):
    for xi, yi in zip(X, y):
        model.learn(xi, yi)

with torch.no_grad():
    pred = model.predict(X)
    acc = ((pred > 0.5).float() == y).float().mean().item()
    print("pred =\n", pred)
    print("acc =", acc)
```

### 6.3 训练时你应该看什么

看三件事就够了：

1. `pred` 是否把两类分开了
2. 准确率是否到 `1.0`
3. 输出是否塌成全 0 或全常数

如果输出接近：

- `[[0], [1], [1], [0]]` 附近：说明学到了
- `[[0], [0], [0], [0]]`：大概率塌了
- 只对一个正样本输出高，另一个正样本输出低：通常是参数不稳

## 7. XOR 怎么可视化

XOR 的可视化建议分成两种。

### 7.1 看单个样本的内部动力学

你仓库已经有现成脚本：`visualization/visualization.py`

它更适合看：

- 某个固定输入/目标对在训练轮次中，能量怎么变
- `vf / x / vb` 怎么靠近
- `W_f @ W_b` 离单位矩阵有多远

示例命令：

```bash
python3 visualization/visualization.py \
  --data_mode manual \
  --train_mode batch_rounds \
  --dims 2 8 1 \
  --batch_size 1 \
  --rounds 60 \
  --input_values -1 1 \
  --target_values 1 \
  --ws_lr 0.01 \
  --num_inference_iterations 100 \
  --update_u_with increment \
  --save_plot_path visualization/runs/xor_single_energy.png \
  --save_weight_plot_path visualization/runs/xor_single_weight.png
```

这个命令的意义是：

- 输入固定为 `[-1, 1]`
- 目标固定为 `[1]`
- 连续训练 60 轮
- 保存能量图和权重一致性图

如果你想完整覆盖 XOR 四个点，就把四种输入分别跑一遍。

### 7.2 看整个 2D 输入空间上的分类边界

这个更适合向老师展示“最后学到了什么形状”。

```python
import numpy as np
import torch
import matplotlib.pyplot as plt

def predict_grid(model, x_min=-1.5, x_max=1.5, y_min=-1.5, y_max=1.5, steps=200, chunk=1024):
    xs = np.linspace(x_min, x_max, steps)
    ys = np.linspace(y_min, y_max, steps)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]

    outs = []
    with torch.no_grad():
        for i in range(0, len(grid), chunk):
            batch = torch.tensor(grid[i:i + chunk], dtype=torch.float32)
            pred = model.predict(batch)
            outs.append(pred.cpu())
    zz = torch.cat(outs, dim=0).numpy().reshape(steps, steps)
    return xx, yy, zz

xx, yy, zz = predict_grid(model)

plt.figure(figsize=(6, 6))
plt.contourf(xx, yy, zz, levels=30, cmap="RdBu_r", alpha=0.75)
plt.colorbar(label="ThreeQ raw output")
plt.scatter(X[:, 0], X[:, 1], c=y[:, 0], cmap="RdBu_r", edgecolors="k", s=100)
plt.title("ThreeQ on XOR")
plt.xlabel("x1")
plt.ylabel("x2")
plt.tight_layout()
plt.show()
```

你可以这样解释图：

- 红蓝区域表示模型在整个平面上的输出
- 四个数据点是否落在正确区域，说明分类边界是否学对
- 如果边界不是直线，说明模型确实学到了非线性结构

### 7.3 关于 `threeq/baselines/XOR.py`

这个文件也会画图，但它是普通网络：

- `nn.Linear -> ReLU -> nn.Linear`
- 用 `torch.optim.SGD`
- 记录第一层权重轨迹

它的价值是：

- 可以帮你理解“XOR 需要隐藏层”
- 可以给老师展示普通神经网络的权重如何移动

但它不能替代 ThreeQ 的结果。

## 8. Two-Moons 为什么是第二步

`two-moons` 是 2 维、非线性、可视化友好的二分类任务：

- 比 XOR 真实得多
- 比高维图像任务简单得多
- 非常适合画决策边界

它正好用来回答下一个问题：

- ThreeQ 在一个连续的二维非线性分类任务上，最后能学出什么边界？

## 9. Two-Moons 怎么准备数据

推荐做法：

1. 用 `make_moons` 生成数据
2. 划分训练/测试集
3. 用训练集统计量做标准化
4. 标签改成 one-hot

示例代码：

```python
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=400, noise=0.12, random_state=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=1,
    stratify=y,
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = F.one_hot(torch.tensor(y_train), num_classes=2).float()
y_test = F.one_hot(torch.tensor(y_test), num_classes=2).float()
```

为什么推荐 one-hot：

- 你这个 ThreeQ 实现输出层没有 softmax
- 用单个标量输出时，当前局部更新规则比较容易偏到一边
- 我本地测试中，one-hot 明显比单标量稳定

## 10. Two-Moons 最小可跑训练脚本

```python
import sys
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append("threeq")
from ThreeQ_predictive_demo import ThreeQPredictiveDemo

X, y = make_moons(n_samples=400, noise=0.12, random_state=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = F.one_hot(torch.tensor(y_train), num_classes=2).float()
y_test = F.one_hot(torch.tensor(y_test), num_classes=2).float()

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=1, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=1, shuffle=False)

model = ThreeQPredictiveDemo(
    dims=[2, 8, 2],
    batch_size=1,
    device="cpu",
    seed=1,
    ws_lr=0.003,
    vf_coeff=0.5,
    num_inference_iterations=50,
    num_predict_iterations=1,
    num_learn_iterations=1,
    num_update_ws_iterations_in_predict_iterations=0,
    num_update_ws_iterations_in_learn_iterations=1,
    update_u_with="increment",
    update_xs_scheme="all_at_once",
    is_x_gated_by_u=True,
)

for epoch in range(20):
    for xb, yb in train_loader:
        model.learn(xb, yb)

def accuracy(loader):
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model.predict(xb)
            correct += (pred.argmax(dim=1) == yb.argmax(dim=1)).sum().item()
            total += yb.size(0)
    return correct / total

print("train acc =", accuracy(train_loader))
print("test acc =", accuracy(test_loader))
```

## 11. Two-Moons 怎么可视化

Two-moons 最重要的是画决策边界。

### 11.1 决策边界图

```python
import numpy as np
import torch
import matplotlib.pyplot as plt

def predict_class_grid(model, x_min, x_max, y_min, y_max, steps=250, chunk=1024):
    xs = np.linspace(x_min, x_max, steps)
    ys = np.linspace(y_min, y_max, steps)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]

    preds = []
    with torch.no_grad():
        for i in range(0, len(grid), chunk):
            batch = torch.tensor(grid[i:i + chunk], dtype=torch.float32)
            out = model.predict(batch)
            cls = out.argmax(dim=1)
            preds.append(cls.cpu())

    zz = torch.cat(preds).numpy().reshape(xx.shape)
    return xx, yy, zz

x_min = X_train[:, 0].min().item() - 0.5
x_max = X_train[:, 0].max().item() + 0.5
y_min = X_train[:, 1].min().item() - 0.5
y_max = X_train[:, 1].max().item() + 0.5

xx, yy, zz = predict_class_grid(model, x_min, x_max, y_min, y_max)

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.35)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train.argmax(dim=1), cmap="coolwarm", s=20, edgecolors="k")
plt.title("ThreeQ decision boundary on two-moons")
plt.xlabel("x1")
plt.ylabel("x2")
plt.tight_layout()
plt.show()
```

老师通常最容易接受的结果图就是这个：

- 两个半月形数据点
- 中间一条明显非线性的分界面

### 11.2 看隐藏层表征

如果你想再进一步，可以在 `predict()` 之后取出隐藏层状态：

```python
with torch.no_grad():
    _ = model.predict(X_train)
    hidden = model.xs[1].cpu()
```

如果隐藏层是 8 维，你可以：

- 直接画前两维
- 或者用 PCA 压到 2 维再画

这样能看到不同类别在隐藏表示空间里是不是被拉开了。

## 12. 如果训练失败，先查这几件事

### 12.1 XOR 学不动

优先排查：

1. `update_u_with` 有没有设成 `"increment"`
2. `num_inference_iterations` 是否太小
3. 网络是不是过深了
4. 输出是不是阈值判断，而不是误以为必须接近 1.0000

### 12.2 Two-Moons 卡在 50%

优先排查：

1. 标签是否改成了 one-hot
2. 输入是否做了 `StandardScaler`
3. batch 是否太大
4. 深度是否过深
5. 学习率是否太大

我在本地测试里，下面这些设置比较容易出问题：

- 单标量输出的 two-moons
- 深层结构，比如 `2 -> 16 -> 8 -> 2`
- 不做标准化
- 一开始就用大 batch

## 13. 你可以怎么向老师汇报

一个简洁但完整的汇报结构可以是：

1. 先说明 ThreeQ 是一种带状态松弛和局部权重更新的模型，不是普通 BP。
2. 先在 XOR 上验证它能不能学到线性不可分问题。
3. 展示 XOR 四个点的最终输出，说明可以分对。
4. 展示 XOR 的单样本能量曲线，说明内部状态在收敛。
5. 再展示 two-moons 的决策边界图和测试准确率。
6. 最后说明当前实现对浅层网络更稳定，对 one-hot 输出更友好。

## 14. 一个推荐的最终作业版本

如果你现在就要尽快做出一版能讲清楚的结果，我建议你直接做这套：

### XOR

- 模型：`dims=[2, 8, 1]`
- 参数：`ws_lr=0.01`, `num_inference_iterations=100`, `update_u_with="increment"`
- 结果展示：
  - 四个输入点的最终输出表
  - 单样本能量趋势图
  - 2D 决策边界图

### Two-Moons

- 数据：`make_moons(n_samples=400, noise=0.12)`
- 预处理：`StandardScaler`
- 标签：one-hot
- 模型：`dims=[2, 8, 2]`
- 参数：`ws_lr=0.003`, `num_inference_iterations=50`, `batch_size=1`, `epochs=20`
- 结果展示：
  - 训练/测试准确率
  - 决策边界图

## 15. 参考资料

### 仓库内代码

- `threeq/ThreeQ_predictive_demo.py`
- `visualization/visualization.py`
- `threeq/baselines/XOR.py`

### 官方文档

- scikit-learn `make_moons`
  - https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html
- scikit-learn `train_test_split`
  - https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- scikit-learn `StandardScaler`
  - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- PyTorch `DataLoader` / `TensorDataset`
  - https://docs.pytorch.org/docs/stable/data

## 16. 最后一句话

对你这份代码来说，最实用的策略不是“追求很复杂的网络”，而是：

- 先用 XOR 把 ThreeQ 的训练机制讲明白
- 再用 two-moons 把非线性分类边界展示出来
- 参数优先选浅层、`increment` 更新、标准化输入、one-hot 输出

这样最容易做出一版老师看得懂、你自己也能解释清楚的结果。
