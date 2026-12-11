# PCN & 3Q：预测编码网络与预测树突模型

计算神经科学导论（intro to NeuSci）期末小组作业的开源仓库。

内容是我们复现和探索的两类生物可信学习模型：

- **PCN**（Predictive Coding Network，预测编码网络）：各层用局部预测误差做推断（更新节点值 x）和学习（更新权重 W），不需要反向传播。
- **3Q 模型**（ThreeQ，即预测树突模型 Predictive Dendrite Model）：神经元调整突触强度，使胞体活动与树突输入之间的失配最小，来自宋余杭等人的论文 *Predictive dendrites as a foundation for biological learning*（见 [`paper/`](paper/)）。

## 目录结构

代码按三类整理：**PCN 代码**、**3Q 代码**、**可视化**。各类下的 `legacy/` 是早期版本，已不再使用，留作参考，不保证能直接运行。

```
PCN-3Q/
├── pcn/                             ── PCN 代码相关
│   ├── PCN.py                           PCN 实现（housing / linear 数据集）
│   ├── PCN_note.ipynb                   PCN 概念笔记与实验（可视化用 PCN-Demo 的 Tools）
│   ├── PCNnote.ipynb                    PCN 学习笔记
│   ├── question.md                      过程中的问题记录
│   ├── numpy_prototype/                 最早的 numpy 版 PCN 原型及其运行记录
│   ├── checkpoints/                     PCN 训练保存的检查点
│   └── legacy/                          早期 PCN 版本（线性、非线性、双向 PCN 等）
├── threeq/                          ── 3Q 代码相关
│   ├── ThreeQ_predictive_demo.py        3Q 模型（demo / housing / xor / two_moon）
│   ├── THREEQ_XOR_TWOMOONS_TUTORIAL.md  3Q 在 XOR 和 two-moons 上的训练与可视化教程
│   ├── barlowtwin.md                    在 3Q 中加入 Barlow Twins 去冗余项的说明
│   ├── baselines/XOR.py                 XOR 的普通反向传播网络基线，用来和 3Q 对比
│   ├── checkpoints/                     3Q 训练保存的检查点
│   └── legacy/                          早期 3Q 版本
├── visualization/                   ── 可视化相关
│   ├── visualization.py                 3Q 训练过程中能量与权重对齐的趋势图
│   ├── generate_vis.py                  生成 PCN 交互可视化网页（依赖 generate_vis_support.py）
│   ├── interactive/                     可直接用浏览器打开的网页
│   │   ├── 3Q.html                          3Q 答辩演示：1-1-1 网络，打开即自动循环播放
│   │   ├── 3Q_v0.html                       3Q 交互演示（早期版）及 3Q_interactive_PLAN.md 实现计划
│   │   ├── PCN_training.html                PCN 训练过程可视化
│   │   └── PCN_linear_vis.html              generate_vis.py 生成的 PCN 可视化
│   ├── figures/
│   │   ├── pcn/                             PCN 可视化图和动图
│   │   └── threeq/                          3Q 结果图：housing/、xor_two_moons/、training_trends/（含指标数据）、early/
│   └── legacy/                          早期可视化脚本
├── paper/                           论文（bioRxiv 2026，CC BY 4.0）及引用信息
└── third_party/                     相关开源仓库（git 子模块）
    ├── PDM/                             论文官方代码 Bogacz-Group/PDM（MIT）
    └── PCN-Demo/                        PCN 学习示例 MenlinYan/PCN-Demo
```

## 快速开始

以下命令都在仓库根目录运行。

```bash
git clone --recurse-submodules https://github.com/RobinTian-7/PCN-3Q.git
cd PCN-3Q
pip install torch torchvision numpy matplotlib seaborn scikit-learn imageio tqdm

# PCN
python pcn/PCN.py --dataset linear

# 3Q 模型（结果图保存在 threeq/runs/）
python threeq/ThreeQ_predictive_demo.py --dataset xor
python threeq/ThreeQ_predictive_demo.py --dataset two_moon

# 可视化
python visualization/generate_vis.py --dataset linear --dims 2 4 1   # 生成 PCN 交互网页 pcn_vis.html
python visualization/visualization.py --data_mode housing            # 3Q 训练趋势图，保存在 visualization/runs/
```

各脚本的完整参数用 `python <脚本> --help` 查看。`visualization/interactive/` 里的网页直接用浏览器打开即可。

### 3Q 答辩演示页

用浏览器打开 `visualization/interactive/3Q.html` 即可，不需要服务器。

- **网络图**：每层是一根竖直数轴，x（圆点）、vf / vb（胶囊）、u（菱形）都按数值在轴上上下移动。没被固定的 x 可以用鼠标上下拖动。
- **自动运行**：页面打开后自动开始训练。1-1-1 网络在 25 轮内把输出从 0.29 学到 2.00（目标 2），然后停 3 秒，再从头循环演示。默认中速每轮约 3 秒：预测阶段结束后停 0.5 秒，看清输出和目标差多少；权重更新后停约 0.9 秒，再进入下一轮。
- **固定初值**：w_f = (1, 0.5)，w_b = (0.5, 0.5)，每次演示的过程完全一样。
- **参数**：w_lr 0.3，x_lr 0.9，每个阶段迭代 25 步。
- **训练结果**：前向权重 w_f 学成 (1, 2)；反向权重 w_b 学成 (1, 0.5)，正好是前向权重的倒数。
- **快捷键**：空格 播放/暂停，R 重来，1 / 2 / 3 慢 / 中 / 快，Esc 关闭高级设置。
- **高级设置**：右上角按钮打开，可以改网络结构、学习率、目标值、初始化等，也能单步运行。
- **地址参数**：
  - `?autoplay=0` 打开后不自动播放；
  - `?mode=presentation` 用于嵌入幻灯片，会隐藏按钮，收到 `threeq-presentation-play` 消息后才开始播放。

已经克隆但没带子模块的话，运行 `git submodule update --init`。

## 论文与官方代码

> Song, Y., Innocenti, F., Mirkhani, N., Bozkurt, B., Ivan, M., Aziz, A., Lukasiewicz, T., King, A. J., Clopath, C., Akerman, C., Harper, N. S., & Bogacz, R. (2026). *Predictive dendrites as a foundation for biological learning*. bioRxiv. https://doi.org/10.64898/2026.10.21.760638

论文的官方复现代码在 [`third_party/PDM`](https://github.com/Bogacz-Group/PDM)，每个子目录对应论文中的一组图，各自有独立环境和说明。

## 许可

`paper/` 中的论文按 CC BY 4.0 转载，版权归原作者所有；`third_party/` 中的子模块遵循各自仓库的许可。
