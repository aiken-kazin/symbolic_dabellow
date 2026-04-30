import torch
from torch import nn

class PermutedAxes(nn.Module):
    """
        Represents a PyTorch layer that permutes the axes of its input.
        Assumes a fixed 0-th axes (minibatch samples).
    """
    def __init__(self,
                 new_axes_order):
        super(PermutedAxes, self).__init__()
        print(f"new axes order: {new_axes_order}")
        self.axes_order = [0] + [new_axis + 1 for new_axis in new_axes_order]
        
    def forward(self, input):
        return torch.permute(input, self.axes_order)
# END class PermutedAxes
