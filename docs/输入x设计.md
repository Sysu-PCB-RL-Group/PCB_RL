# 输入 x 设计（精简版）

> 日期：2026-12-11（2026-12-24 schema v2：node 解耦重构：显式 `component_id`、固有 mm 尺寸）  
> 范围：记录 `x` 的完整输入建模；`G`、`node`、`net`、`pad`、`spatial` 已定。  
> 目的：描述当前板子、当前局面；不描述后续放置计划。

## 1. 总体口径

- `x` 是当前局面表示，不是动作序列，也不是未来布局计划。
- 移动单位是**元器件**，不是单个 pad。
- 只考虑**信号 net**；电源/GND 及其 net 不进入 `G` 和 `net_array`。
- 电源/GND 对应的 pad 仍保留在 `pad_array`，用于碰撞和空间占用。
- 坐标统一使用板框相对坐标；未布局元件不保留专家最终坐标。
- **id 口径（schema v2）**：
  - `component_id`：node 表上的显式本地稠密 id（`(N,) int32 = 0..N-1`，当前等于行号）；
  - `pad_id`：仍为 pad 表行号（隐式 `0..M-1`）；`component_pad_ids` 存 pad 行号；
  - `net_id`：仍为 signal net 行/列号（隐式 `0..K-1`）；`pad_net_id` 存 net 行号或 `-1`；
  - `pad_com_id`、`component_pad_ptr` 下标、`G_component_ids` 均引用 **component_id** 域。
- 节点固有几何 `node_w_mm/node_h_mm` 用物理 mm（不除板 L/H）；板框相对归一化在使用时（encoder 前处理）用 `board[L,H]` 完成。
- 结构和索引全局；状态字段当前：
  - 全局静态：`G`、`node_attr`、`pad_array`、`board`；
  - 当前状态：`node_state`、`net_array`、`spatial_fine`、`spatial_coarse`。
- 不设独立 `mask` 块：
  - `is_placed` 放在 `node_state`；
  - padding mask 由 batching 生成；
  - 动作合法掩码留在 env / 策略侧，不混入 `x`。

## 2. x 的输入块

| 输入块 | 内容 | 静态/动态 |
|---|---|---|
| `G` | 元件级信号 net 超图 | 静态 |
| `node_attr` | 元件固有属性 | 静态 |
| `node_state` | 元件当前布局状态 | 动态 |
| `pad_array` | pad bbox、所属元件、net 归属 | 静态 |
| `net_array` | 每个信号 net 的当前状态 | 动态 |
| `spatial_fine` | `3 × 200 × 200` 细粒度局面矩阵 | 动态 |
| `spatial_coarse` | `1 × 20 × 20` 粗粒度密度矩阵 | 动态 |
| `board` | `[L, W]` | 静态 |

所有空间量只由**已布局**元件和 pad 派生，不包含未布局元件的专家坐标。

## 3. G 的设计

### 3.1 结构

```text
V = {component_id}
E = {net_id}
H: net_id -> [component_id, ...]   # 去重、无序
```

- `G`：无向、元件级超图。
- `H`：二值关联矩阵 `N × K`；`H[i, k] = 1` 表示元件 `i` 属于 net `k`。

### 3.2 节点

- 板上全部元器件；可动机械件也是节点。
- 无信号 net 的元件保留为孤立节点。
- `G` 只存 `component_id`；节点属性在 `node_attr`，当前状态在 `node_state`。

### 3.3 超边

- 只保留信号 net；电源/GND 已过滤。
- 超边端点是元件；同一元件在同一 net 上多个 pad 只记一次。
- 至少连接 2 个不同元件的信号 net 形成超边；单元件 net 的 pad 仍在 `pad_array`。
- 不同 net 连接同一组元件时，保留为不同超边。

### 3.4 对齐关系

- `pad_array.net_id`（`pad_net_id`）指向 `G` 的 net 索引（`-1` = 非信号 net）。
- `pad_array.com_id`（`pad_com_id`）指向 `component_id`。
- `node_attr.pad_ids`（`component_pad_ptr / component_pad_ids`）指向 `pad_array` 行号。
- `G_component_ids` 存 `component_id`；`net_array` 按 `G` 的 net 索引对齐。
- net 的权威成员是 pad；`G` 是元件级投影。
- 当前 `component_id` 是本地稠密 `0..N-1`（等于 node 行号）；`pad_id`/`net_id` 仍为对应表行号。

## 4. node 的设计

### 4.1 `node_attr`：静态（固有属性与板无关）

| 字段 | 存储 | 说明 |
|---|---|---|
| `component_id` | `(N,) int32`，显式 | 本地稠密 id `0..N-1`（当前=node 行号）；不是特征，供 pad/G 引用 |
| `node_type_id` | `(N,) int16` | 元件功能类型类别 id（0~44）；**一维 int 存储**，encoder 内再 embedding |
| `node_w_mm` | `(N,) float32` | 元件 θ=0 时 pad 联合 bbox 宽，**物理 mm**（不除板 L） |
| `node_h_mm` | `(N,) float32` | 元件 θ=0 时 pad 联合 bbox 高，**物理 mm**（不除板 H） |
| `pad_ids` | `component_pad_ptr` + `component_pad_ids` | 元件包含的 pad 行号；结构字段，不是数值特征 |
| `node_is_movable` | `(N,) bool` | 固定件标记；`1=可动`、`0=固定` |

- 固有大小的唯一来源是 `node_w_mm/node_h_mm`；下游要相对板尺寸时在 encoder 前处理除以 `board L/H`；面积、长宽比均派生。
- 零 pad 机械件：`node_w_mm = node_h_mm = 0`。
- `pad_ids` 用 `component_pad_ptr / component_pad_ids` 变长存储；`pad_com_id` 为其逆映射（均引用 `component_id`）。
- `node_is_movable` 同时用于动作掩码；固定件仍保留在 `node_attr` / `G` / `pad_array` 中。
- 同型号 footprint/pad 模板跨板复用（方案 B）尚未启用：当前仍是板内实例表；本版先把尺寸改回固有 mm、id 显式化，解除对板 L/H 和行序的隐式耦合。

### 4.2 `node_state`：当前布局状态

| 字段 | 说明 |
|---|---|
| `is_placed` | 当前是否已布局 |
| `x_norm` | 当前板框相对 x；未布局置 0 |
| `y_norm` | 当前板框相对 y；未布局置 0 |
| `rot` | 当前转换角 `0/1/2/3` |
| `layer` | 当前顶层/底层 |

- `x / y / rot / layer` 是当前布局信息，不是全局属性。
- 未布局元件保留行，`is_placed = 0`，状态字段置零。
- `layer` 与 `rot` 存整数类别，one-hot/embedding 在 encoder 内完成。

## 5. net 的设计

### 5.1 `net_array`：当前值

`net_array` 为 `K × 3`，与 `G` 的 net 索引对齐：

| 字段 | 说明 |
|---|---|
| `n_placed_pads` | 当前已放的、属于该 net 的 pad 数 |
| `placed_bbox_w` | 已放 pad 的当前 bbox 宽，按板宽归一化 |
| `placed_bbox_h` | 已放 pad 的当前 bbox 高，按板高归一化 |

- bbox 用已放 pad 中心点计算；0 或 1 个已放 pad 时 `w = h = 0`。
- 未开始的 net 保留零行，不删除。

### 5.2 派生字段

- 总 pad 数：从 `pad_array.net_id` 统计；`G` 是元件级超图，不能单独给出总 pad 数。
- 完成状态：`empty / partial / complete`，由 `n_placed_pads` 和总 pad 数派生。
- 完成比例：`n_placed_pads / total_pads`。
- bbox 面积：`placed_bbox_w × placed_bbox_h`。
- `n_placed_components`、`placed_hpwl`：需要时现算，不存入 `net_array`。

## 6. pad 的设计

`pad_array` 是全局静态 bbox 表，一行一个 pad。

| 字段 | 说明 |
|---|---|
| `id` | pad 在板内的唯一索引 |
| `com_id` | 所属元器件的 `component_id` |
| `net_id` | 信号 net 索引；电源/GND/no-net 为 `null` |
| `x` | pad bbox 中心相对元件锚点的局部 x，θ=0，mm |
| `y` | pad bbox 中心相对元件锚点的局部 y，θ=0，mm |
| `w` | pad bbox 宽，mm |
| `h` | pad bbox 高，mm |
| `layer_relation` | `0=同元件层`，`1=反层`，`2=贯穿两层` |

- 局部 bbox：`[x - w/2, x + w/2] × [y - h/2, y + h/2]`。
- pad 没有独立位姿；全局位置由 `node_state` 的元件位姿派生。
- 碰撞只在不同元件的 pad 之间判断；同一元件内部 pad 不互判。
- 两个 pad 至少共享一层才可能碰撞；板框约束用 pad 全局 AABB 是否在板框 bbox 内。
- 碰撞和 HPWL 使用 mm 坐标，不使用归一化坐标。
- `shape`、`angle`、`pad_number`、`drill` 不进入 `x`。

## 7. spatial 的设计

### 7.1 `spatial_fine`：`3 × 200 × 200`

| 通道 | 定义 |
|---|---|
| `occupied` | 已布局 pad 的全局 AABB 占位；0/1；电源/GND pad 也参与 |
| `net_coverage` | 信号 net bbox 覆盖计数；只统计至少 2 个已放 pad 的 net；按 active net 数归一化 |
| `net_center_density` | 信号 net 当前中心的平滑密度；只统计至少 1 个已放 pad 的 net |

- `free = 1 - occupied`，不单独占通道。
- `net_coverage` 的 bbox 用已放 pad 中心点，与 `net_array` 同口径。
- `net_center_density` 用已放 pad 中心均值作为 net 中心，在中心处加高斯核，再按 active net 数归一化。
- 三通道均按板框 bbox 归一化到 `200 × 200`；不设 `board_mask`。

### 7.2 `spatial_coarse`：`1 × 20 × 20`

粗粒度密度只统计已布局元件的锚点：

\[
D_{a,b} = \sum_{i \in \text{placed}}
\mathbf{1}\left[
(\lfloor 20x_i \rfloor, \lfloor 20y_i \rfloor)=(a,b)
\right]
\]

- 每个粗格对应板框的 `1/20 × 1/20`；
- 机械件也计入；
- 归一化：`log1p(D) / log1p(D_max)`；
- 不做上采样，直接作为 `1 × 20 × 20` 输入。

## 8. 维度

**raw x 存储字段（schema v2）**

| 部分 | 原始维度/形态 |
|---|---|
| `G` | 变长 `N × K`，CSR：`G_net_ptr (K+1)` + `G_component_ids (E)` |
| `component_id` | `N`（id，不是特征） |
| `node_type_id` | `N`（1 维 int16 类别） |
| `node_w_mm`, `node_h_mm` | `N × 2`（物理 mm） |
| `node_is_movable` | `N` |
| `node_state` | `N × 9`（`is_placed`1 + `x/y`2 + `rot`4 + `layer`2） |
| `pad_array` | 每 pad 7 数值（局部 mm `x/y/w/h` + `layer_relation` 类别）+ `pad_com_id` / `pad_net_id` 引用 |
| `net_array` | 每 net 3（`n_placed_pads` + `placed_bbox_w/h`） |
| `board` | 2（`[L,H]` mm） |
| `spatial_fine` | `3 × 200 × 200` |
| `spatial_coarse` | `1 × 20 × 20` |

**encoder 输入维度（示例：统一字段编码接口）**

| 部分 | 维度 |
|---|---|
| `node` | `type embedding 8 + slot embedding 8 + w/h 2 + movable 1 + node_state 9 = 28`（w/h 在 encoder 前按板 L/H 归一化） |
| `pad` | 每 pad `4 (x/L,y/H,w/L,h/H) + layer one-hot 3 + placed 1 + 全局 x/y 2 = 10` |
| `net` | 每 net `动态 5 + 静态 net_total/net_deg 2 = 7` |
| `spatial_fine` | `3 × 200 × 200` |
| `spatial_coarse` | `1 × 20 × 20` |

`component_id / pad 行号 / net 行号` 是索引，不计入特征维度；`type_id` 的 one-hot/embedding 是 encoder 侧转换，不是 x 存储内容。

## 9. 备注

- 当前代码中 `env/obs_spec.py` 的 `spatial (8, 200, 200)` 和 `piece (3,)` 仅作参考；本文是新输入表示，不要求沿用旧结构。
- `x` 的输入建模到此完成；各分支的 encoder 和融合方式另文。
