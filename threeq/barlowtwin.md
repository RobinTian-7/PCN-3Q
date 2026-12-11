# Barlow Twins in ThreeQ — 实现说明

## 做了什么

在 `ThreeQ_predictive_demo.py` 的 `ThreeQPredictiveDemo` 里加入了
**Barlow Twins 冗余消除（redundancy-reduction）** 正则项，
以一个额外的局部权重更新的形式叠加在原有的预测误差更新之上。

---

## 背景：Barlow Twins 的核心思想

Barlow Twins（Zbontar et al., 2021）的损失函数：

```
L = Σ_i (C_ii - 1)²  +  λ · Σ_{i≠j} C_ij²
       不变性项                冗余消除项
```

- `C` 是两个增强视图 zA、zB 的归一化表示之间的**跨样本互相关矩阵**
- 对角线趋近 1 → 两视图表示对齐（不变性）
- 非对角线趋近 0 → 不同维度之间去相关（去冗余）

---

## 为什么这里只用冗余消除项

ThreeQ 是**单视图监督**学习，没有两个增强视图。
在单视图情况下，C 变成自相关矩阵，
对角线经过 batch normalize 后**恒等于 1**，不变性项自动为 0，
剩下的有意义信号只有**冗余消除项**：

```
L_decor = λ · Σ_{i≠j} C_ij²
```

其中 `C_ij = (1/B) Σ_b z_n[b,i] · z_n[b,j]`，
`z_n` 为隐层激活的 batch-normalized 版本。

---

## 数学推导：从 loss 到权重更新信号

对 `z_n` 的梯度：

```
∂L_decor / ∂z_n[b,k]  =  (4λ/B) · Σ_{j≠k} C_kj · z_n[b,j]
                       =  (4λ/B) · (z_n @ C_off)[b,k]
```

其中 `C_off = C - diag(diag(C))`（对角线清零）。

这个梯度信号 `dz ∈ R^{B×D}` 告诉我们：
**如果某两个神经元的激活高度相关，就给它们施加一个相互排斥的更新。**

将 `dz` 当作 post-synaptic 信号，套用 ThreeQ 原有的 Hebbian 规则：

```
ΔW_forward[l]  +=  barlow_lr · get_dw(pre=xs[l], post=dz)
               =  barlow_lr · Σ_b (xs[l,b] ⊗ dz[b])
```

---

## 代码改动清单

### 1. `__init__` — 新增两个参数（第 57-58 行附近）

```python
barlow_enabled=None, # None = 自动；True/False = 显式开关
barlow_lr=0.0,    # 0 = 关闭；建议从 ws_lr 的 1/10 开始试
barlow_lam=0.005, # Barlow Twins 原论文默认值
```

存入 `self.barlow_enabled` / `self.barlow_lr` / `self.barlow_lam`。
其中：

- `barlow_enabled=None` 时，保持旧行为：`barlow_lr > 0` 自动启用
- `barlow_enabled=True` 时，要求 `barlow_lr > 0`
- `barlow_enabled=False` 时，即使设置了 `barlow_lr` 也不会启用

### 2. 新方法 `_barlow_decorr_signal`（第 240-256 行）

```python
@torch.no_grad()
def _barlow_decorr_signal(self, z: torch.Tensor) -> torch.Tensor:
    B = z.shape[0]
    if B < 2:
        return torch.zeros_like(z)
    z_n = (z - z.mean(0)) / (z.std(0) + 1e-8)
    C = (z_n.T @ z_n) / B
    C_off = C - torch.diag(torch.diagonal(C))
    return (4.0 / B) * self.barlow_lam * (z_n @ C_off)
```

- B < 2 时返回零（单样本无法计算跨样本相关）
- 全程 `no_grad`，与原有局部规则框架保持一致

### 3. `update_ws` — 追加 Barlow 更新（第 283-286 行）

```python
# 在原有 _update_w(ws_lr) 之后：
if self.barlow_enabled and l < self.num_layers - 2:
    barlow_post = self._barlow_decorr_signal(self.xs[l + 1])
    self._update_w(w=w, pre=pre, post=barlow_post, w_lr=self.barlow_lr)
```

条件 `l < self.num_layers - 2` 确保：
- 只作用于**隐层**（排除输出层，输出层的激活由任务目标决定，强行去相关会破坏分类边界）
- 输入层不受影响（xs[0] 是固定输入）

### 4. `run_demo` / `train_epoch` — 透传参数

两个构造 `ThreeQPredictiveDemo` 的地方都加了：

```python
barlow_enabled=getattr(args, "barlow_enabled", None),
barlow_lr=getattr(args, "barlow_lr", 0.0),
barlow_lam=getattr(args, "barlow_lam", 0.005),
```

### 5. argparse — 新增显式开关和超参数

```
--barlow / --no-barlow  显式开启/关闭；默认 None（自动）
--barlow_lr   float  默认 0.0   （0 = 关闭）
--barlow_lam  float  默认 0.005
```

---

## 如何使用

```bash
# two_moons，开启 Barlow Twins
python ThreeQ_predictive_demo.py --dataset two_moons \
    --batch_size 32 \
    --barlow \
    --barlow_lr 0.001 \
    --barlow_lam 0.005

# two_moons，显式关闭 Barlow Twins（即使传了 lr 也不会启用）
python ThreeQ_predictive_demo.py --dataset two_moons \
    --batch_size 32 \
    --no-barlow \
    --barlow_lr 0.001

# housing，更大的 lambda
python ThreeQ_predictive_demo.py --dataset housing \
    --batch_size 64 \
    --barlow \
    --barlow_lr 0.0005 \
    --barlow_lam 0.01
```

> **注意**：`barlow_lr > 0` 且 `batch_size = 1` 时，相关矩阵无法计算，
> `_barlow_decorr_signal` 会自动返回零向量，相当于无效果。
> 建议 `batch_size >= 16`。

---

## 直觉上发生了什么

```
标准 ThreeQ 更新：           ΔW  ∝  pre ⊗ (xs - vf)   ← 减少预测误差
Barlow 追加项：             ΔW  ∝  pre ⊗ dz_decor     ← 减少神经元冗余
```

两者叠加：权重既要让网络准确预测，又要让隐层神经元尽量编码不同的特征，
避免多个神经元学到"同一件事"（collapse / redundancy）。

---

## 与完整 Barlow Twins 的区别

| 特性 | 完整 Barlow Twins | 当前实现 |
|------|-------------------|---------|
| 视图数量 | 两个增强视图 | 单视图 |
| 不变性项 | 有 | 无（单视图自相关对角线恒=1） |
| 冗余消除项 | 有 | 有 |
| 更新方式 | 梯度下降（backprop） | 局部 Hebbian 规则（no_grad） |
| 需要 optimizer | 是 | 否 |
