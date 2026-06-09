**Towards-a-standardised-performance-evaluation-protocol-for-cooperative-marl**

NeurIPS'2022



本文更加细致地审视了这种快速发展，重点关注大量合作式 MARL 研究中所采用的评估方法。作者对 2016 年至 2022 年发表的 75 篇论文进行了详细的元分析，揭示了一些令人担忧的趋势，这些趋势使人们开始怀疑该领域真实的进展速度。作者提出了一个面向合作式 MARL 的标准化性能评估协议。作者认为，如果这一标准协议能够被广泛采用，将大大提升未来研究的有效性和可信度，使复现和可重复性更加容易，也能帮助该领域更准确地衡量长期进展，因为研究者可以在不同工作之间进行更合理、更可靠的比较。最后，作者公开发布了本文元分析所使用的数据，并提供了开源的评估工具库，以支持未来关于 MARL 评估方法的进一步研究。

![image-20260609102837965](img/image-20260609102837965.png)

Figure 2：同一个算法、同一个 benchmark，在不同论文中报告出的性能差异很大，同时，早期 MARL 论文很少做 ablation study，导致很难判断性能提升到底来自算法创新，还是来自实现优化、超参数、训练技巧或评估方式的差异。



![image-20260609102937107](img/image-20260609102937107.png)

Figure 3：MARL 论文在统计汇总和不确定性报告上缺乏统一标准。不同论文使用 mean、median、maximum 或根本不说明汇总方式；不确定性有的用 standard deviation，有的用 confidence interval，有的用 IQR，也有相当一部分完全不报告不确定性。更严重的是，很多论文没有说明 evaluation interval，也没有说明每次评估用了多少 evaluation runs，独立训练 run 的数量也差异很大。这使得论文之间的结果比较缺乏统计可信度。



![image-20260609103044936](img/image-20260609103044936.png)

Figure 4：MARL 评估存在明显的 benchmark 依赖和环境过拟合问题。SMAC 和 MPE 尤其常用，很多论文只在一个环境上评估，虽然该环境内部有多个 maps/tasks，但论文往往只挑少数场景来报告。作者可能无意或有意选择对自己算法更有利的 maps，形成 cherry-picking。SMAC 中许多常用地图到 2021 年已经接近 100% win rate，说明社区可能已经对这些固定 benchmark 过拟合，继续在这些地图上刷分未必能真实反映算法进步。



![image-20260609103223502](img/image-20260609103223502.png)

Figure 5：作者用 SMAC 原始实验数据重新分析，展示了“地图选择”本身就能改变算法比较结论。使用全部 14 个 SMAC maps 时，QMIX 相比 VDN、COMA、IQL 表现更强；但如果只抽取 6 个 maps，结论就可能变成 VDN 和 QMIX 差异不明显，甚至 VDN 在 sample efficiency 上更好。这说明 MARL 论文如果没有固定、统一的测试场景集合，算法优劣结论很容易被评估子集选择左右。



![image-20260609103431375](img/image-20260609103431375.png)

Figure 6：MARL 论文中的评估参数非常不统一，包括训练多少 timesteps、隔多久 evaluation、每次 evaluation 跑多少 episodes 等。训练步数本身会显著影响结果，因此如果不同论文用不同 compute budget 却直接比较性能，就不公平。结果应该结合计算预算解释，而不是只看最终 win rate。



<img src="img/image-20260609103843776.png" alt="image-20260609103843776" style="zoom:80%;" />

**论文提出的 Cooperative MARL 标准化性能评估协议，核心意思是：以后做合作式 MARL 实验时，不要各篇论文随意设定评估方式，而应尽量采用统一的训练预算、评估频率、统计指标和报告格式，从而让不同算法之间的比较更公平、更可复现。**

第一，默认评估参数。建议总训练步数设为 2 million timesteps；每个算法做 10 个独立训练 runs；每隔 10000 timesteps 做一次评估；每次评估跑 32 个独立 evaluation episodes。这些默认值不是绝对规则，但可作为社区统一比较的起点。

第二，性能与不确定性量化。每个任务上都应报告 return，同时也报告环境特定指标，例如 SMAC 中的 win rate。在每个 evaluation interval 上，对 32 个 evaluation episodes 的结果求均值，并给出 95% confidence interval。对整个环境内多个任务进行汇总时，应使用归一化后的 absolute return，并基于训练过程中找到的最佳 joint policy 额外跑 320 个 evaluation episodes。跨任务汇总时，不建议只用简单 mean 或 median，而推荐使用 IQM、optimality gap、95% stratified bootstrap confidence interval、probability of improvement 和 performance profile 等更稳健的统计工具。

第三，结果报告。论文应完整报告实验细节，包括超参数、代码级优化、计算资源、框架版本和评估设置。结果展示上，既要给每个 task 的曲线和表格，也要给环境层面的综合指标，还应报告 ablation study，说明性能提升到底来自哪些组件。最后，作者应公开原始实验数据和代码，方便后续论文复现和公平比较。