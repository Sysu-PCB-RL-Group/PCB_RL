# 输入 x 设计（精简版）

> 日期：2026-12-11  
> 范围：记录 `x` 的完整输入建模；`G`、`node`、`net`、`pad`、`spatial` 已定。  
> 目的：描述当前板子、当前局面；不描述后续放置计划。

## 1. 总体口径

- `x` 是当前局面表示，不是动作序列，也不是未来布局计划。
- 移动单位是**元器件**，不是单个 pad。
- 只考虑**信号 net**；电源/GND 及其 net 不进入 `G` 和 `net_array`。
- 电源/GND 对应的 pad 仍保留在 `pad_array`，用于碰撞和空间占用。
- 坐标统一使用板框相对坐标；未布局元件不保留专家最终坐标。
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

- `pad_array.net_id` 指向 `G` 的 net 索引。
- `node_attr.pad_ids` 指向 `pad_array`。
- `net_array` 按 `G` 的 net 索引对齐。
- net 的权威成员是 pad；`G` 是元件级投影。

## 4. node 的设计

### 4.1 `node_attr`：全局静态

| 字段 | 说明 |
|---|---|
| `type_id` | 元件功能类型，由 `ref` 前缀归并；机械件作为类型之一 |
| `w_norm` | 元件 θ=0 时 pad 联合 bbox 宽，按板宽归一化 |
| `h_norm` | 元件 θ=0 时 pad 联合 bbox 高，按板高归一化 |
| `pad_ids` | 元件包含的 pad 索引；结构字段，不是数值特征 |
| `node_is_movable` | 固定件标记；单独数组，`1=可动`、`0=固定` |

- 尺寸的全局量只有 `w_norm`、`h_norm`；面积、长宽比均派生。
- 零 pad 机械件：`w_norm = h_norm = 0`。
- `pad_ids` 用 `component_pad_ptr / component_pad_ids` 变长存储。
- `node_is_movable` 同时用于动作掩码；固定件仍保留在 `node_attr` / `G` / `pad_array` 中。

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

| 部分 | 维度 |
|---|---|
| `G` | 变长 `N × K`，建议稀疏关联 |
| `node_attr` | `10` = `type_id` embedding 8 + `w_norm/h_norm` 2 |
| `node_is_movable` | `1` |
| `node_state` | `9` = `is_placed` 1 + `x/y` 2 + `rot` 4 + `layer` 2 |
| node 合计 | `20` |
| `pad_array` | 每 pad `7` = `x/y/w/h` 4 + `layer_relation` one-hot 3 |
| `net_array` | 每 net `3` |
| `board` | `2` |
| `spatial_fine` | `3 × 200 × 200` |
| `spatial_coarse` | `1 × 20 × 20` |

`id / com_id / net_id` 是索引，不计入特征维度。

## 9. 备注

- 当前代码中 `env/obs_spec.py` 的 `spatial (8, 200, 200)` 和 `piece (3,)` 仅作参考；本文是新输入表示，不要求沿用旧结构。
- `x` 的输入建模到此完成；各分支的 encoder 和融合方式另文。
