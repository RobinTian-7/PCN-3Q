# PCN Interactive Demo — 实现计划

## 概览

单文件 HTML（vanilla JS + SVG），无需后端，浏览器内直接运行 PCN 逻辑。

---

## 一、PCN 逻辑（JS 移植自 PCN.py）

### 数据结构
- `xs[l]`：第 l 层节点值（Float32Array，长度 = dims[l]）
- `vs[l]`：第 l 层预测值，`vs[l+1] = f(W[l] @ xs[l] + b[l])`
- `es[l]`：误差，`es[l] = xs[l] - vs[l]`
- `ws[l]`：权重矩阵（dims[l+1] × dims[l]），随机种子初始化

### 核心步骤
```
update_vs:   vs[l+1] = activation_post( W[l] @ activation_pre(xs[l]) + b[l] )
update_x(l): new_x[l] = x[l] - x_lr * (e[l] - W[l].T @ e[l+1])   （clamped 层跳过）
update_ws:   dW[l] = es[l+1] ⊗ xs[l].T;   W[l] += w_lr * dW[l]
```

### Predict（clamp 输入）
1. `xs[0]` 锁定为输入值
2. 循环 N 次：`update_vs` → `update_xs`（跳过所有 clamped 层）
3. 动画每 iter 一帧

### Learn（clamp 输入 + 输出）
1. `xs[0]` 锁定输入，`xs[-1]` 锁定目标
2. 循环 N 次：`update_vs` → `update_xs`（跳过所有 clamped 层）
3. 收敛后 `update_ws`
4. 动画：inference 阶段每 iter 一帧，weight update 单独一帧

### 自定义 Clamp
- 用户可对任意层的任意维度单独设置 clamp/free
- Predict 和 Learn 按钮只是预设了默认 clamp 配置，可在此基础上叠加用户自定义

---

## 二、视觉设计（参考 Fig2 风格）

### 整体布局
```
[网络可视化区域 主体]          [右侧控制面板]
  层0杆   层1杆   层2杆          网络结构设置
  (输入)  (隐藏)  (输出)         激活函数选择
                                 超参数 (x_lr, w_lr, iter数)
                                 随机种子
                                 Predict / Learn 按钮
                                 动画速度
                                 Energy 显示
```

### 每一"层"的杆（Pole）
- 垂直细杆，灰色，固定在画布上
- 杆的高度对应值域范围，**自动缩放**：根据当前所有 x/v 动态调整，上下各留 15% 余地
- **x（圆圈）**：蓝色圆形，垂直位置 = 该维度的值，可上下拖拽
- **v（方块）**：灰/蓝方形，垂直位置 = 预测值，不可拖拽（只读，随推理更新）
- **Clamped 状态**：圆圈变红，加锁图标，不可拖拽
- **Error**：圆圈与方块之间的竖线，颜色编码误差方向（红=正，蓝=负），线宽编码大小

### 层间连接（权重）
- 全连接：每个 xs[l] 圆圈 → xs[l+1] 方块（v）均有连线
- 线宽编码权重绝对值，颜色编码正负（蓝=正，红=负）
- 权重更新时有过渡动画
- **权重显示开关**：控制面板可一键隐藏/显示所有连线（默认显示）

### 多维度支持
- 初始 dims=[1,1,1]：每根杆上只有一个圆/方
- 用户可增减维度，杆上出现多个圆/方，垂直均匀分布但各自独立移动
- 杆的宽度随维度数量横向扩展

---

## 二·五、Bias 设置

- 默认 `bias=False`，控制面板可切换开关
- 开启后每层有独立 bias 向量，随种子初始化

---

## 三、交互功能

### 拖拽神经元
- 拖拽圆圈（x）在杆上上下滑动 → 实时更新对应维度的值
- 仅 free（非 clamped）的圆圈可拖拽
- 拖拽过程中旁边显示当前数值

### Pin/Clamp 切换
- 右键单击圆圈 或 点击锁图标 → 切换该维度的 clamp 状态
- Clamped 后颜色变红，无法拖拽
- 上方显示输入框可直接键入值（clamped 时）

### 网络结构配置（右侧面板）
- 初始结构 [1, 1, 1]，可以修改各层维度数（整数输入框）
- 可增减层数
- "Reset Network"：按当前种子重新初始化权重

### 激活函数
- 可选：None / ReLU / Tanh / Sigmoid
- 施加位置：pre-bias（作用在 Wx 上）或 post-bias（作用在 Wx+b 上）
- 每层独立设置

### 运行模式
四种运行粒度，独立触发：

| 按钮 | 行为 |
|------|------|
| **Step** | 单步：执行 1 次 inference iter（update_vs + update_xs），动画暂停在该帧 |
| **Predict** | 只跑 inference（N iter），默认 clamp 输入层，不更新权重 |
| **Learn** | 跑 inference（N iter）+ weight update，默认 clamp 输入+输出 |
| **Run Epoch** | 执行完整一轮：Predict → Learn 连续，Learn 结束后自动刷新 x，再开始下一轮 |

**x 的刷新策略（每轮 Predict 前）**，控制面板可选：
- `Cold start`：所有自由层 x 归零
- `Random init`：在指定范围内随机（范围可设，默认 `[-0.5, 0.5]`）

**重启键（Reset Network）**：
- 按当前种子重新初始化全部权重（和 bias，若开启）
- 重置所有 x/v/e 为零
- 清空 Energy 曲线历史

### 动画控制
- 速度滑块（iter/秒，默认 10 iter/s）
- 进度显示：当前第几 iter / 总 iter 数
- 运行中可 Pause / Resume / Stop

### 超参数（右侧面板）
- x_lr（default 0.01）
- w_lr（default 0.01）
- inference iterations（default 50）
- 随机种子（default 42）

---

## 四、状态显示

- 每层下方显示 xs[l] 的数值向量
- 每层显示当前 energy = sum(es[l]²)
- 右侧 Energy 曲线图（随 iter 更新，折线图）

---

## 五、文件结构

```
PCN_INTEERACTIVE/
├── index.html          # 主入口，全部逻辑内联
├── PLAN.md             # 本文件
└── 41593_2023_1514_Fig2_HTML.png.webp   # 风格参考
```

---

## 六、实现顺序

1. PCN 核心逻辑（JS）+ 单元测试（console）
2. 静态 SVG 布局：杆、圆、方块渲染
3. 拖拽交互 + clamp 切换
4. Predict / Learn 按钮 + 逐 iter 动画
5. 右侧控制面板（超参、结构、激活函数）
6. 权重线渲染 + 更新动画
7. Energy 曲线图
8. 多维度支持（dims > 1）
9. 视觉细节打磨（颜色、字体、过渡）

---

## 待确认问题

（已全部解答，无待确认项）
