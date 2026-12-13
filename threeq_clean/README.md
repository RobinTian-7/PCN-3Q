# `threeq_clean`: 规范模块化 3Q / 预测树突模型（PDM）PyTorch 实现

本目录基于宋余杭团队论文 *Predictive dendrites as a foundation for biological learning*（bioRxiv 2026）及官方代码蓝本（`third_party/PDM/xor/firing_rate_xor.py` 与 `third_party/PDM/contrastive_pdm/src/PredictiveErrorPropagationFullClampNoFreePhase.py`），从零重新实现了一套模块化、经单元测试验证的 3Q / PDM PyTorch 代码，包含标准基线实验、全 0 平凡解坍缩复现实验，以及面向队友 A 的防坍缩 Hook 插件接口。

> 原有 `threeq/` 与 `third_party/` 目录均保持只读未改动。

---

## 1. 目录结构

```text
threeq_clean/
├── __init__.py                 # 包导出入口
├── activations.py              # ReLU / Identity / HardSigmoid / Tanh 及其门控导数
├── model.py                    # ThreeQNetwork 核心实现（含 reg_fn 防坍缩 Hook 接口）
├── diagnostics.py              # 坍缩诊断（死神经元/零激活比例、跨样本方差、幅值、前/后向权重对齐与夹角）
├── datasets.py                 # XOR、Two-Moons、MNIST（纯 IDX 读取 + torchvision 回退）
├── train.py                    # 训练/评估循环、学习率衰减、JSON/CSV 日志保存
├── plotting.py                 # 决策边界、收敛曲线与坍缩诊断四联图绘制
├── experiments/
│   ├── run_xor.py              # 实验 1：XOR 非线性分类基线
│   ├── run_two_moons.py        # 实验 2：Two-Moons 二维非线性分类基线
│   ├── run_mnist.py            # 实验 3：MNIST 784-500-10 全夹紧无自由相标准基线
│   ├── run_collapse.py         # 实验 4：1-1-1 与深层 2-16-8-2 正常收敛 vs 全 0 坍缩对照
│   └── run_all.py              # 一键顺序运行全部四组实验
├── tests/
│   └── test_threeq.py          # pytest 自动化单元测试（16 项检查）
├── results/                    # 实测生成的图表（PNG）与日志（CSV / JSON）
└── README.md
```

---

## 2. 环境要求与一键运行

依赖：`torch`, `numpy`, `matplotlib`, `scikit-learn`, `pytest`（若本地已有 MNIST raw IDX 文件则无需 `torchvision`）。

所有命令在仓库根目录 `PCN-3Q/` 下执行：

```bash
# 1. 运行自动化单元测试（16 项）
pytest threeq_clean/tests/test_threeq.py -v

# 2. 分别运行四组实验
python threeq_clean/experiments/run_xor.py
python threeq_clean/experiments/run_two_moons.py
python threeq_clean/experiments/run_collapse.py
python threeq_clean/experiments/run_mnist.py --device auto --epochs 15

# 无 GPU 时可运行 MNIST 快速子集验证：
python threeq_clean/experiments/run_mnist.py --device cpu --epochs 5 --max-train 10000 --max-test 2000

# 3. 一键运行全部四组实验
python threeq_clean/experiments/run_all.py --device auto --mnist-epochs 15
```

---

## 3. 旧版 `threeq/ThreeQ_predictive_demo.py` Bug 修复对比表

| 问题模块 | 旧版实现缺陷（`threeq/`） | 新版修复方案（`threeq_clean/`） |
|---|---|---|
| 权重梯度批聚合 (`get_dw`) | 使用 `.sum(dim=0)`，更新幅值随 `batch_size` 线性放大，大 batch 易震荡或发散 | 严格采用 batch 均值 `(post.T @ pre) / B`，兼具单样本/mini-batch 一致性与低显存开销 |
| 全局能量函数 (`energy`) | `vfs` 错算 `0..L-1`（含恒零 `vfs[0]`、漏输出层 `vfs[L]`），`vbs` 错算 `1..L`（含恒零 `vbs[L]`、漏输入层 `vbs[0]`） | 严格实现 $E = \sum_{l=1}^{L}\text{MSE}(x^{(l)}, v_f^{(l)}) + \sum_{l=0}^{L-1}\text{MSE}(x^{(l)}, v_b^{(l)})$，同时拆分 `E_hidden` 与 `E_boundary` |
| 状态初始化与预测一致性 | `learn()` 前未重置隐层状态导致跨 batch 泄漏；松弛最后一步更新 `xs` 后直接用过期 `vfs/vbs` 更新权重 | 提供 `reset_before_learn` / `reset_before_predict` 规范控制；松弛结束后强制刷新 `vfs/vbs` 再算能量与权重更新 |
| `increment` 状态动力学 | `update_x` 中误对后向误差 `eb` 乘以 `gate(u)`，冷启动 $u=0$ 时截断目标反馈信号 | 严格对齐官方 PDM 局部梯度 $-\big(\gamma_f(x-v_f)+\gamma_b(x-v_b)\big)$，支持 `constant` 与 `divide_by_slow_loop_index` 衰减 |
| 学习率与初始化 | 前向/后向共用单一 `ws_lr`，未支持分层学习率与 Xavier 统一配置 | 独立配置 `lr_ff`、`lr_fb`（支持标量或逐层列表）与 `xavier_uniform` 初始化，复现官方 `lr_fb << lr_ff` 关键防衰减机制 |
| 防坍缩正则项 (`barlowtwin.md`) | 仅有非对角去冗余项、无方差下界、`B=1` 失效，且正梯度直接 `w.add_` 导致符号相反（最大化相关） | 提供通用 `reg_fn(xs, us)` 插件 Hook（支持 `autograd` 与闭式信号），明确定义返回突触后激活上升方向 $-\nabla_x \mathcal{L}_{\text{reg}}$ |

---

## 4. 基线与坍缩对照实验实测汇总

### 4.1 三组标准基线实验结果

| 实验任务 | 网络结构 | 关键配置 | 训练集准确率 | 测试集准确率（峰值） | 能量收敛 $E$ | 死神经元比例 / 隐层方差 | 结果文件 |
|---|---|---|---:|---:|---:|---:|---|
| **XOR** | `2-16-1` | `mean`, `lr_ff=lr_fb=0.15`, `gating=True`, 300 ep, `bs=4`, CPU | **100.00%** (MSE `0.0031`) | **100.00%** | `1.7911 → 0.5415` | `31.25%` / `7.77e-3` | `results/xor/` |
| **Two-Moons** | `2-32-2` | `increment`, `lr_ff=0.05`, `lr_fb=0.002`, `gating=True`, 60 ep, `bs=16`, CPU | **86.67%** | **89.00%** (`89.00%`) | `1.9661 → 0.8305` | `0.00%` / `4.99e-3` | `results/two_moons/` |
| **MNIST** | `784-500-10` | 全夹紧无自由相无 JEPA，`lr_ff=0.005`, `lr_fb=0.001`, `decay=0.95`, `x_lr=0.6`, 20 steps, `bs=20`, 15 ep, RTX 4060 GPU (`259.7s`) | **82.42%** (Val `81.81%`) | **82.97%** (**`83.07%`** @ ep14；官方 5-seed 峰值 `82.84%`) | `0.2356 → 0.0685` | `0.00%` / `4.01e-4` | `results/mnist/` |

> **给队友 A 的诊断线索**：在 MNIST 15 epoch 训练中，虽未发生硬死亡（`dead=0.00%`），但隐藏层跨样本激活方差仍从初始 `7.51e-3` 缓慢收缩至 `4.01e-4`，表明无自由相 3Q 存在天然的隐层收缩趋势，正是引入 JEPA / VICReg 方差约束的直接突破口。

### 4.2 坍缩到全 0 平凡解对照实验结果

1. **1-1-1 场景（对齐队友 B 动画，`x=1, y=2`, 80 steps）**：
   - **正常收敛（正初值 `wf=(1, 0.5), wb=(0.5, 0.5)`）**：自由相输出 `pred_y = 1.9999`，隐层能量 `E_hidden = 0.0`，总能量 `3.27e-9`，权重互逆对齐 `wf0 * wb0 = 1.0000`、`wf1 * wb1 = 1.0000`。
   - **坍缩 A（负初值 `wf0=-0.5, wb1=-0.5`, 无门控）**：隐层锁死 `x1 = 0`，无门控更新迫使权重衰减至 0（`wf0 = -1.81e-5`, `wb1 = -9.53e-24`），**隐层能量欺骗性地归零（`1.25 → 3.27e-10`）**，自由相输出永久锁死于 `0.0000`。
   - **坍缩 B（负初值, 有门控）**：`gate(x1) = 0` 使所有权重更新严格为 0，参数冻结在初值，输出锁死于 `0.0000`。

2. **多隐层网络场景（Two-Moons, `seed=42`, 60 epochs）**：

| 组别 | 结构与配置 | 测试准确率 | 隐层能量 $E_{\text{hidden}}$ | 总能量 $E$ | 死神经元比例 (`dead`) | 零激活比例 (`zero`) | 隐层跨样本方差 |
|---|---|---:|---:|---:|---:|---:|---:|
| **正常收敛** | `2-32-2`, `lr_ff=0.05`, `lr_fb=0.002`, `gating=True` | **93.00%** | `0.1400 → 0.0352` | `1.9212 → 0.8677` | **0.00%** | 49.14% | `2.95e-3` |
| **深层全 0 坍缩** | `2-16-8-2`, `init_scale=0.35`, `lr_ff=lr_fb=0.05`, `gating=False` | **51.00%**（随机猜测） | `0.0486 → 4.81e-15`（归零） | `1.5146 → 1.5000`（边界下限） | **100.00%** | **100.00%** | **`2.03e-19`** |

---

## 5. 给队友 A：10 行代码接入 JEPA / VICReg 防坍缩 Hook

`ThreeQNetwork.update_weights()` 内置了 `reg_fn(xs, us)` 回调接口（支持在 Hook 内部使用 `torch.autograd.grad` 计算梯度或直接返回闭式更新信号；默认**不经过** `gate(x)` 截断，以便在死区中“拉活”神经元）。

信号约定：返回一个字典 `{layer_idx: delta_post}`，其中 `delta_post` 与 `xs[layer_idx]` 同形状，方向为**最小化正则损失的梯度反方向** $-\nabla_{x^{(l)}} \mathcal{L}_{\text{reg}}$。

```python
import torch
from threeq_clean import ThreeQNetwork

def jepa_vicreg_hook(xs, us, target_std=0.2, cov_weight=0.04):
    h = xs[1].detach().requires_grad_(True)                    # 取出隐藏层表示 [B, D]
    std = torch.sqrt(h.var(dim=0, unbiased=False) + 1e-4)      # 跨样本标准差
    var_loss = torch.relu(target_std - std).mean()             # 方差下界（防全 0 坍缩）
    h_c = h - h.mean(dim=0, keepdim=True)                      # 零均值化
    cov = (h_c.T @ h_c) / max(h.shape[0] - 1, 1)               # 协方差矩阵
    cov_loss = cov.fill_diagonal_(0.0).pow(2).mean()           # 去冗余（协方差正则）
    (grad_h,) = torch.autograd.grad(var_loss + cov_weight * cov_loss, h)
    return {1: -grad_h}                                        # 返回上升方向 -dL/dh

model = ThreeQNetwork(dims=[784, 500, 10], lr_ff=0.005, lr_fb=0.001, reg_fn=jepa_vicreg_hook, reg_lr=0.01)
# 训练时直接调用 model.learn(x_batch, y_batch)，无需修改任何 3Q 核心代码！
```

> 若队友 A 需要引入带 EMA 目标编码器的完整 JEPA Predictor，只需将上述函数封装为带 `__call__(self, xs, us)` 方法的可调用类，在 `__call__` 中计算预测器损失与方差约束并同步更新 EMA 权重，随后直接传给 `ThreeQNetwork(..., reg_fn=my_jepa_hook, reg_lr=...)` 即可。
