"""The three helpers the downloaded segmentation code imports.

The original module of that project pulls in many packages that are not needed for inference.
"""
import numpy as np
import torch


def fix_params(model):
    for parameter in model.parameters():
        parameter.requires_grad = False


def img2tensor(picture):
    """An RGB picture or array to a 1 x 3 x height x width float tensor with values 0-255."""
    return torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None].float()


def tensor2img(*args, **kwargs):
    raise NotImplementedError("not used by the color lock")
