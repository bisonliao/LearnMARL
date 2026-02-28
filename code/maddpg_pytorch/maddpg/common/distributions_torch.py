"""
PyTorch 版本的分布，用于 MADDPG 策略。主要支持连续动作 (Box) 的 DiagGaussian。
"""
import torch
import torch.nn as nn
import numpy as np

try:
    from gymnasium import spaces as gym_spaces
except ImportError:
    from gym import spaces as gym_spaces


class Pd(object):
    """概率分布基类"""
    def flatparam(self):
        raise NotImplementedError
    def mode(self):
        raise NotImplementedError
    def sample(self):
        raise NotImplementedError


class PdType(object):
    """参数化概率分布族"""
    def param_shape(self):
        raise NotImplementedError
    def sample_shape(self):
        raise NotImplementedError
    def sample_dtype(self):
        raise NotImplementedError
    def pdfromflat(self, flat):
        return self.pdclass()(flat)


class DiagGaussianPdType(PdType):
    """
    对角高斯：多元高斯的一种，为动作的每个维度各设一组 (均值, 标准差)，各维独立。
    协方差矩阵为对角阵（非对角元为 0），参数共 2*d 个，采样即每维 μ_i + σ_i * N(0,1)。

    关于“维度之间语义冲突”（例如左移 vs 右移）：本项目未建模维度间的协方差，默认各维独立。
    可这样理解：(1) 策略学的是“均值”，可以学到左高右低或右高左低，从期望上就避免同时左移+右移；
    (2) 环境会把多维动作合成一个效果（如加权或合成速度），左+右可能部分抵消；
    (3) 探索时各维独立加噪，偶尔会同时采到左、右都偏大，属于探索与稳定性的折中。
    若希望显式建模“互斥”，可改用全协方差高斯或别的动作参数化（如方向+幅值）。
    """
    def __init__(self, size):
        self.size = size

    def pdclass(self):
        return DiagGaussianPd

    def param_shape(self):
        return [2 * self.size]

    def sample_shape(self):
        return [self.size]

    def sample_dtype(self):
        return torch.float32


class DiagGaussianPd(Pd):
    """
    对角高斯的具体分布：flat = [μ_1..μ_d, log(σ_1)..log(σ_d)]，采样 a_i = μ_i + σ_i * N(0,1)。
    用 logstd 而不是 std 是为了保证 σ > 0 且便于神经网络无界输出。
    """
    def __init__(self, flat):
        self.flat = flat
        mean, logstd = flat.chunk(2, dim=-1)
        self.mean = mean
        self.logstd = logstd
        self.std = torch.exp(logstd)

    def flatparam(self):
        return self.flat

    def mode(self):
        return self.mean

    def sample(self):
        return self.mean + self.std * torch.randn_like(self.mean)

    def entropy(self):
        """对角高斯的熵：0.5 * dim * (1 + log(2*pi)) + sum(logstd)。用于 TensorBoard 等监控。"""
        return torch.sum(self.logstd + 0.5 * (np.log(2 * np.pi) + 1), dim=-1)


class SoftCategoricalPdType(PdType):
    """用于 Discrete 动作空间（输出 softmax 概率）"""
    def __init__(self, ncat):
        self.ncat = ncat

    def pdclass(self):
        return SoftCategoricalPd

    def param_shape(self):
        return [self.ncat]

    def sample_shape(self):
        return [self.ncat]

    def sample_dtype(self):
        return torch.float32


class SoftCategoricalPd(Pd):
    def __init__(self, flat):
        self.flat = flat
        self.logits = flat

    def flatparam(self):
        return self.flat

    def mode(self):
        return torch.softmax(self.logits, dim=-1)

    def sample(self):
        u = torch.rand_like(self.logits)
        return torch.softmax(self.logits - torch.log(-torch.log(u + 1e-8) + 1e-8), dim=-1)


def make_pdtype(ac_space):
    """根据动作空间类型创建对应的 PdType"""
    if isinstance(ac_space, gym_spaces.Box):
        assert len(ac_space.shape) == 1
        return DiagGaussianPdType(ac_space.shape[0])
    elif isinstance(ac_space, gym_spaces.Discrete):
        return SoftCategoricalPdType(ac_space.n)
    elif isinstance(ac_space, gym_spaces.MultiDiscrete):
        nvec = ac_space.nvec
        return SoftCategoricalPdType(int(np.prod(nvec)))  # 简化：展平为单 softmax
    elif isinstance(ac_space, gym_spaces.MultiBinary):
        return DiagGaussianPdType(ac_space.n)  # 用高斯近似
    else:
        raise NotImplementedError("action space {} not supported".format(type(ac_space)))
