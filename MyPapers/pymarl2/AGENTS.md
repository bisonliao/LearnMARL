这个项目是我的论文KAN-QMIX的代码, 其中包括很多已有的Baselines的代码，例如QMIX/VDN/VMIX/VDN等等，而KAN-QMIX是我的论文提出的新方法。

KAN-QMIX的主要优势是可解释性和信用分配可视化。
- 组合：QMIX + CTDE价值分解 + KANs
- 核心想法：用 KAN 替代 QMIX 的 hypernetwork/mixer MLP，让 `Q_tot=f(Q_1,...,Q_n,s)` 的非线性贡献曲线更可解释。
- 卖点：能画出每个 agent Q 对全局 Q 的边函数，解释信用分配；同时测试是否比 QPLEX/WQMIX 更稳。
- 风险：KAN 可能训练慢，需主打“小模型、可解释、参数效率”。
