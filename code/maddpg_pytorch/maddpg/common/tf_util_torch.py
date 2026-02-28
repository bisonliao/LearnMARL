"""
PyTorch 工具：设备管理、模型保存/加载。对应原 tf_util.py 的保存/加载与会话相关逻辑。
"""
import os
import torch


def get_device(use_cuda=True):
    """获取计算设备"""
    if use_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_state(fname, map_location=None):
    """
    从路径加载 checkpoint。
    fname: 目录或 checkpoint 文件路径；若为目录则加载该目录下的 state.pt。
    返回加载的 state dict（若有 'trainers' 等则返回完整 checkpoint）。
    """
    if map_location is None:
        map_location = torch.device("cpu")
    path = fname
    if os.path.isdir(path):
        path = os.path.join(path, "state.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError("No checkpoint at {}".format(path))
    return torch.load(path, map_location=map_location)


def save_state(fname, obj):
    """
    保存 checkpoint 到路径。
    fname: 目录或文件路径；若为目录则保存为 fname/state.pt。
    """
    path = fname
    if os.path.isdir(path) or not path.endswith(".pt"):
        path = os.path.join(path.rstrip("/"), "state.pt")
    # 确保最终保存文件的父目录存在（例如传入 ../chkpt/simple_push 时需要创建 simple_push）
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(obj, path)
    return path
