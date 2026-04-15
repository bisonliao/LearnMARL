**LNS2+RL-Combining Multi-agent Reinforcement Learning with Large Neighborhood Search in Multi-agent Path Finding**

AAAI, 2025

### 1、Introduction

多智能体路径规划（MAPF）是物流和仓库管理中的一个关键组成部分，其重点是为在已知环境中的机器人团队规划最短无碰撞路径。

这个领域有很多算法，其中LNS2，是一种优先规划（prioritized planning ）算法，PP+SIPPS。它的特点是快、对于比较简单的场景很有效，但是在复杂场景下会有较多的碰撞。

而基于MARL的算法，训练慢却在复杂场景下质量比PP类算法高（碰撞更少）。

论文把两者结合起来，扬长避短，这个方法叫做 LNS2+RL。在训练的早期阶段，使用费时的基于MARL的算法搜索碰撞少的路径，后期则切换到PP+SIPPS算法，依赖SIPPS算法进一步修复agent没有达到的目标。

实验中，我们只训练了一个MARL模型，把它用于 LNS2+RL，在很多agent密度很高的不同场景测试，这些场景下的团队大小、地图结构都不同于训练时候的场景。实验结果显示效果很好。而且我们还在一个真实的仓库环境测试了 LNS2+RL。

#### 为什么不能简单的用图论中的最短路径搜索解决？

<img src="img/image-20260414092558336.png" alt="image-20260414092558336" style="zoom:80%;" />

### 2、Prior Work

### 3、Background

<img src="img/image-20260414081843119.png" alt="image-20260414081843119" style="zoom:80%;" />

### 4、Method

![image-20260414090316262](img/image-20260414090316262.png)

<img src="img/image-20260415154406566.png" alt="image-20260415154406566" style="zoom:80%;" />

### 5、Experiments

摘录一张图，更详细的见原文

![image-20260414090800900](img/image-20260414090800900.png)

乍一看，觉得奇怪，似乎点画线是成功率对吧（上升趋势），每个子图下，红色的都没有绿色的高，也就是LNS2+RL打不过LNS2呀。

再结合上面说的CP只对LNS2+RL / LNS2有效，那点画线应该是CP，不是成功率，实线才是成功率，就说得通了。因为x轴也不是训练时间，而是agent个数

### 6、Conclusion

本文提出 LNS2+RL，一种将多智能体强化学习（MARL）与大邻域搜索（LNS2）融合的新型 MAPF 算法。其核心思路是：在迭代修复的早期阶段，用 MARL 规划器替代传统的 PP+SIPPS，以更高质量（更少冲突）的路径应对高难度子问题；随着冲突减少，算法自适应切换回快速的 PP+SIPPS，高效清理剩余冲突，从而在解质量与计算效率间取得平衡。实验表明，LNS2+RL 在高密度、复杂地图任务上，成功率与剩余冲突数均显著优于 LNS2、LaCAM、EECBS 和 SCRIMP 等基线方法，且在真实仓库混合仿真中验证了其实用性。

### 7、代码开放

提供了代码，[这里](https://github.com/marmotlab/LNS2-RL)



### 8、附录

#### 8.1 LNS2算法

抛开工程封装和数学符号，LNS2 的算法骨架其实只有 4 行逻辑：

```
1. 快速初始化：给所有智能体跑一遍基础路径（允许碰撞）
2. 循环直到无冲突或超时：
   ① 挑出 K 个“最麻烦”的智能体（冲突多/路径差）
   ② 只重规划这 K 个，把其他人的路径当移动路障
   ③ 若新方案冲突数 ≤ 旧方案 → 替换；否则丢弃
3. 返回当前路径集
```

假设有一个5x5的格子世界，每个格子要么是空的，要么是障碍物，要么是目的地，以3个agent为例，有如下示例代码，亲测可运行：

```python
import heapq
import copy
import random

'''
在 MAPF 中，“路径”确实必须严格满足两个条件：
1)绝对避开静态障碍物（硬约束，地图上的墙/固定设施）；
2)从起点连续移动/等待，最终抵达终点。
正因为如此，初始化绝不是随便连线，它确实需要一个路径搜索算法。LNS2 故意放宽了“智能体间无冲突”的要求，换来了 O(N·T·logT) 的线性级初始化速度
'''

# ================= 1. 环境配置 =================
GRID_SIZE = 5
MAX_TIME = 15  # 路径最大时间步（超出则视为等待）
HARD_OBSTACLES = {(1, 2), (2, 2), (3, 2)}  # 静态硬障碍（垂直墙）

# 3个智能体：起点与目标
AGENTS = {
    'A1': {'start': (0, 0), 'goal': (4, 4)},
    'A2': {'start': (0, 4), 'goal': (4, 0)},
    'A3': {'start': (2, 0), 'goal': (2, 4)}
}
# 邻居移动方向：上下左右+等待
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]

# ================= 2. 基础工具函数 =================
def manhattan(p1, p2): #曼哈顿距离
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def pad_path(path, max_t, goal):
    """将路径补齐到 max_t 长度，到达目标后自动填充等待动作"""
    padded = path[:]
    while len(padded) < max_t + 1:
        padded.append(goal)
    return padded

def is_valid(x, y):
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and (x, y) not in HARD_OBSTACLES

# ================= 3. 冲突检测 (CP计算) =================
def compute_cp(paths, max_time):
    """
    计算 Colliding Pairs (CP) 总数。
    包含两类冲突：
      1. 顶点冲突：同一时刻 t 占据同一格子
      2. 交换冲突：t 与 t+1 时刻互换位置。因为同一时刻交换位置，一定会碰撞，格子间移动的通道是单双工的。
    """
    cp_count = 0
    agents = list(paths.keys())
    for t in range(max_time):
        # 统计 t 时刻位置分布
        pos_map = {}
        for aid in agents:
            p = paths[aid]
            pos = p[t] if t < len(p) else p[-1]
            pos_map.setdefault(pos, []).append(aid)
        
        # 顶点冲突
        for pos, aids in pos_map.items():
            if len(aids) > 1:
                cp_count += 1  # 简化统计：每对冲突计为1
                
        # 交换冲突
        if t < max_time - 1:
            for i in range(len(agents)):
                for j in range(i + 1, len(agents)):
                    a1, a2 = agents[i], agents[j]
                    p1_t  = paths[a1][t]  if t  < len(paths[a1])  else paths[a1][-1]
                    p1_t1 = paths[a1][t+1] if t+1 < len(paths[a1]) else paths[a1][-1]
                    p2_t  = paths[a2][t]  if t  < len(paths[a2])  else paths[a2][-1]
                    p2_t1 = paths[a2][t+1] if t+1 < len(paths[a2]) else paths[a2][-1]
                    if p1_t == p2_t1 and p1_t1 == p2_t:
                        cp_count += 1
    return cp_count

# ================= 4. 初始求解器 (Independent A*) =================
def initial_solver(agents, max_time): # 定义初始路径生成函数，输入为智能体信息字典和最大规划时间步长
    paths = {}# 创建空字典，用于按智能体ID映射并保存最终计算出的路径序列
    for aid, info in agents.items():# 依次遍历环境中的每一个智能体，获取其唯一标识和起点/终点配置
        start, goal = info['start'], info['goal']  # 从配置中提取当前智能体的起始坐标(start)和目标坐标(goal)
        # 初始化A*优先队列(最小堆)，首元素格式为(f估值, 已走步数g, 当前坐标, 历史路径)，
        # 起点g=0, f=启发式距离
        open_set = [(manhattan(start, goal), 0, start, [start])] 
        visited = {start} # 初始化已访问坐标集合，仅包含起点，用于记录搜索树中已展开的节点以防死循环
        best_path = [start] # 初始化最优路径容器，默认存入起点；若队列耗尽未达终点则返回此兜底路径

        while open_set:# 开启A*空间搜索主循环，只要开放列表中还有待扩展节点就继续执行
            # 弹出优先队列中f值(g+h)最小的节点，即当前预估总代价最低的搜索分支
            f, g, curr, path = heapq.heappop(open_set)
            if curr == goal: # 判断弹出的当前坐标是否严格等于目标点坐标
                best_path = path  # 若命中目标，则将当前完整的路径序列记录为找到的最优解
                break # 找到一条从起点到终点的无墙路径后，立即跳出while循环，结束该智能体的独立搜索
            for dx, dy in DIRS:# 遍历预设的5种动作方向：上(0,1)、下(0,-1)、右(1,0)、左(-1,0)、等待(0,0)
                nx, ny = curr[0] + dx, curr[1] + dy# 根据方向向量计算出下一步的候选网格坐标(nx, ny)
                # 【简化处理】初始求解阶段强制跳过“等待”动作，优先追求快速移动以缩短初始化耗时
                if (dx, dy) == (0, 0): continue
                # 双重校验：候选点必须在地图范围内且不是静态硬障碍，同时本次搜索尚未探索过该点
                if is_valid(nx, ny) and (nx, ny) not in visited: 
                    visited.add((nx, ny)) #新坐标标记为“已访问”，阻断后续其他分支再次扩展此点
                    # 计算新位置到终点的曼哈顿距离，作为A*算法的启发式函数h(n)（乐观估计剩余步数）
                    h = manhattan((nx, ny), goal)
                    # 计算新状态f=g+1+h，并将新节点(f, 新g值, 新坐标, 延长后的路径)压入优先队列等待后续比较
                    heapq.heappush(open_set, (g + 1 + h, g + 1, (nx, ny), path + [(nx, ny)])) 
        # 调用补齐函数，将搜索到的路径末尾填充“在终点等待”的动作至max_time长度，并绑定到对应智能体ID           
        paths[aid] = pad_path(best_path, max_time, goal)    
    return paths# 循环结束后，返回包含所有智能体初始路径的字典P；此时路径保证个体可达且不撞墙，但允许智能体间发生时空冲突

# ================= 5. 时空重规划器 (Space-Time A* with Soft Obstacles) =================
def space_time_astar(aid, start, goal, fixed_paths, max_time, soft_penalty=10):
    """
    对应论文 PMDO (Path Finding with Mixed Dynamic Obstacles) 问题。
    将未选中智能体的路径视为“软障碍”，在时空图 (x, y, t) 上搜索。
    启发式忽略软障碍以保证完备性，但 g 值中加入软冲突惩罚。
    """
    # 预处理软障碍时空占用表：soft_obs[t] = set of (x,y)
    soft_obs = {}
    # 遍历所有作为软障碍的已规划路径（未选中智能体）
    for f_aid, f_path in fixed_paths.items():
        # 按时间步 t 提取障碍坐标
        for t, pos in enumerate(f_path):
            # 将 t 时刻的占用位置加入集合，实现同格多智能体去重记录
            soft_obs.setdefault(t, set()).add(pos)

    # 初始化A*优先队列(最小堆)，状态格式为(f估值, g代价, 坐标, 时间步, 路径列表)
    open_set = [(manhattan(start, goal), 0, start, 0, [start])]
    # 记录已探索的时空状态(x,y,t)，防止重复扩展与死循环
    visited = {(start, 0)}
    best_path = [start]  # 兜底路径容器

    # A*主搜索循环：只要开放列表非空就继续扩展
    while open_set:
        # 弹出当前f值(g+h)最小的状态，优先扩展预估总代价最低的分支
        f, g, curr, t, path = heapq.heappop(open_set)

        # 若已到达终点且时间步达到规划上限，说明需要等待，直接终止搜索
        if curr == goal and t >= max_time:
            break
        # 常规到达终点判断（提前抵达也视为可行）
        if curr == goal:
            best_path = path
            break  # 记录完整路径并跳出循环

        # 计算下一离散时间步
        next_t = t + 1
        # 超过规划时间上限则丢弃该分支，避免路径无限延伸
        if next_t > max_time: continue

        # 遍历5种动作：上下左右移动及原地等待(0,0)
        for dx, dy in DIRS:
            # 计算候选下一步的物理坐标
            nx, ny = curr[0] + dx, curr[1] + dy
            # 越界或撞静态硬墙则直接跳过
            if not is_valid(nx, ny): continue

            # 检查软障碍冲突并计算惩罚
            penalty = 0
            # 若下一时刻目标格已被其他智能体占用（软障碍）
            if next_t in soft_obs and (nx, ny) in soft_obs[next_t]:
                penalty = soft_penalty  # 赋予软碰撞惩罚（允许穿越，但大幅增加g代价）

            # 时空剪枝：该(x,y,t)节点已被访问过则跳过
            if (nx, ny, next_t) in visited: continue
            # 标记新时空状态为已探索
            visited.add((nx, ny, next_t))

            # 更新实际代价：基础移动步长1 + 软碰撞惩罚
            new_g = g + 1 + penalty
            # 计算启发式估值h（仅依赖曼哈顿距离，故意忽略软障碍以保证A*完备性）
            h = manhattan((nx, ny), goal)
            # 将新状态按f=new_g+h压入优先队列，路径列表同步延长
            heapq.heappush(open_set, (new_g + h, new_g, (nx, ny), next_t, path + [(nx, ny)]))

    # 将找到的最短路径补齐至max_time长度（终点处填充等待动作）并返回
    return pad_path(best_path, max_time, goal)

# ================= 6. 邻域选择 (Adaptive Neighborhood Selection 简化版) =================
def select_neighborhood(agents, current_paths, subset_size=2):
    """
    LNS2 核心机制：自适应选择需要重规划的智能体子集 As。
    简化实现：统计各智能体参与的冲突数，优先选择冲突最频繁的 K 个。
    """
    conflict_score = {aid: 0 for aid in agents}
    for t in range(MAX_TIME):
        pos_map = {}
        for aid in agents:
            pos = current_paths[aid][t]
            pos_map.setdefault(pos, []).append(aid)
        for pos, aids in pos_map.items():
            if len(aids) > 1:
                for a in aids: conflict_score[a] += 1
                
    # 按冲突分数降序排序，取前 subset_size 个
    sorted_agents = sorted(conflict_score.items(), key=lambda x: x[1], reverse=True)
    return [aid for aid, _ in sorted_agents[:subset_size]]

# ================= 7. LNS2 主循环 =================
def lns2_solver():
    print("🚀 初始化 LNS2 算法...")
    # Line 2: InitialSolver
    paths = initial_solver(AGENTS, MAX_TIME)
    init_cp = compute_cp(paths, MAX_TIME)
    print(f"初始解 CP: {init_cp}")
    
    max_iterations = 50
    for iter_idx in range(1, max_iterations + 1):
        current_cp = compute_cp(paths, MAX_TIME)
        if current_cp == 0:
            print(f"✅ 第 {iter_idx} 轮迭代后无冲突，算法终止。")
            break
            
        # Line 6: selectAgentSet
        subset = select_neighborhood(AGENTS, paths, subset_size=2)
        fixed_paths = {aid: paths[aid] for aid in AGENTS if aid not in subset}
        
        # 为保持优先级规划特性，按子集顺序依次重规划
        new_subset_paths = {}
        temp_fixed = fixed_paths.copy()
        for aid in subset:
            new_subset_paths[aid] = space_time_astar(
                aid, AGENTS[aid]['start'], AGENTS[aid]['goal'], 
                temp_fixed, MAX_TIME, soft_penalty=8
            )
            temp_fixed[aid] = new_subset_paths[aid]  # 更新为后续智能体的软障碍
            
        # 合并新路径
        merged_paths = {**fixed_paths, **new_subset_paths}
        new_cp = compute_cp(merged_paths, MAX_TIME)
        
        # Line 14: 接受条件 (Acceptance Condition)
        # 若新解冲突数 ≤ 旧解，则接受更新（贪心策略）
        if new_cp <= current_cp:
            paths = merged_paths
            print(f"🔄 迭代 {iter_idx}: 接受更新 | 选中 {subset} | CP: {current_cp} -> {new_cp}")
        else:
            print(f"🔄 迭代 {iter_idx}: 拒绝更新 | 选中 {subset} | CP: {current_cp} (新解CP={new_cp})")
            
    return paths

# ================= 运行与结果展示 =================
if __name__ == "__main__":
    final_paths = lns2_solver()
    final_cp = compute_cp(final_paths, MAX_TIME)
    
    print("\n📊 最终路径序列 (x, y) @ timestep 0~5:")
    for aid, path in final_paths.items():
        print(f"{aid}: {path[:6]} ... (目标: {AGENTS[aid]['goal']})")
    print(f"🎯 最终 CP: {final_cp} | 状态: {'✅ 无冲突' if final_cp == 0 else '⚠️ 超时保留最优'}")
```

