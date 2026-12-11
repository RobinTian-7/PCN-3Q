# PCN & 3Q：预测编码网络与预测树突模型

计算神经科学导论（intro to NeuSci）期末小组作业的开源仓库。

内容是我们复现和探索的两类生物可信学习模型：

- **PCN**（Predictive Coding Network，预测编码网络）：各层用局部预测误差做推断（更新节点值 x）和学习（更新权重 W），不需要反向传播。
- **3Q 模型**（ThreeQ，即预测树突模型 Predictive Dendrite Model）：神经元调整突触强度，使胞体活动与树突输入之间的失配最小，来自宋余杭等人的论文 *Predictive dendrites as a foundation for biological learning*（见 [`paper/`](paper/)）。

## 目录结构

```
PCN-3Q/
├── paper/                       论文（bioRxiv 2026，CC BY 4.0）及引用信息
├── code/
│   ├── PCN_0/                   主要代码
│   │   ├── PCN.py                   PCN 实现（housing / linear 数据集）
│   │   ├── ThreeQ_predictive_demo.py  3Q 模型（demo / housing / xor / two_moon）
│   │   ├── visualization.py         训练过程中能量与权重的可视化
│   │   ├── generate_vis.py          生成交互式 PCN 可视化网页（依赖 generate_vis_support.py）
│   │   ├── linear_vis.html          生成好的 PCN 交互可视化
│   │   ├── PCN_INTEERACTIVE/        3Q 交互演示网页（3Q.html）及实现计划
│   │   ├── PCNnote.ipynb            学习笔记
│   │   ├── barlowtwin.md            在 3Q 中加入 Barlow Twins 去冗余项的说明
│   │   ├── question.md              过程中的问题记录
│   │   ├── runs/                    实验图（housing / XOR / two-moons）
│   │   └── not_use/                 早期版本代码（已弃用，留作参考）
│   ├── learning_problem/XOR.py      XOR 学习问题与权重轨迹
│   ├── numpy_prototype/             最早的 numpy 版 PCN 原型
│   ├── PCN_note.ipynb               PCN 概念笔记
│   └── THREEQ_XOR_TWOMOONS_TUTORIAL.md  3Q 在 XOR 和 two-moons 上的训练与可视化教程
├── slides/                      展示用网页：3Q.html（3Q 交互演示）、PCN.HTML（PCN 训练可视化）
├── results/                     3Q 训练指标与趋势图
└── third_party/                 相关开源仓库（git 子模块）
    ├── PDM/                     论文官方代码 Bogacz-Group/PDM（MIT）
    └── PCN-Demo/                PCN 学习示例 MenlinYan/PCN-Demo
```

## 快速开始

```bash
git clone --recurse-submodules https://github.com/RobinTian-7/PCN-3Q.git
cd PCN-3Q
pip install torch torchvision numpy matplotlib seaborn scikit-learn imageio tqdm

cd code/PCN_0
python PCN.py --dataset linear                      # PCN
python ThreeQ_predictive_demo.py --dataset xor      # 3Q 模型，XOR
python ThreeQ_predictive_demo.py --dataset two_moon # 3Q 模型，two-moons
python generate_vis.py --dataset linear --dims 2 4 1  # 生成 PCN 交互可视化网页
```

各脚本的完整参数用 `python <脚本> --help` 查看。交互演示网页（`slides/*.html`、`code/PCN_0/PCN_INTEERACTIVE/3Q.html`）直接用浏览器打开即可。

已经克隆但没带子模块的话，运行 `git submodule update --init`。

## 论文与官方代码

> Song, Y., Innocenti, F., Mirkhani, N., Bozkurt, B., Ivan, M., Aziz, A., Lukasiewicz, T., King, A. J., Clopath, C., Akerman, C., Harper, N. S., & Bogacz, R. (2026). *Predictive dendrites as a foundation for biological learning*. bioRxiv. https://doi.org/10.64898/2026.10.21.760638

论文的官方复现代码在 [`third_party/PDM`](https://github.com/Bogacz-Group/PDM)，每个子目录对应论文中的一组图，各自有独立环境和说明。

## 许可

`paper/` 中的论文按 CC BY 4.0 转载，版权归原作者所有；`third_party/` 中的子模块遵循各自仓库的许可。
