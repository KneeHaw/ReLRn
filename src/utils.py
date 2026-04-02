import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import os
import numpy as np
import dill

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    

def save_checkpoint(state, filename='checkpoint.pth'):
    reported_L = state["best_loss"]
    print(f"Saving checkpoint! Val Loss = {reported_L}")
    torch.save(state, filename, pickle_module=dill)
    
class IterTimer:
    def __init__(self, total):
        self.total = total
        self.accum = 0

    def __enter__(self):
        self.start = time.time()
        print(f"Entering timer with {self.total} iterations")
        self.print()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        build_str = "".join(['#'] * 10)
        build_str = '[' + build_str + ']' + f"   Iter {self.accum}/{self.total}"
        print(build_str)
        print(f"Execution took {self.end - self.start} seconds\n\n")

    def update(self, add_line=None):
        self.accum += 1
        self.print(add_line)

    def print(self, add_line=None):
        LINE_UP = "\033[A"
        frac = int((self.accum / self.total) * 100)
        hashes = frac // 10
        slashes = (frac % 10) // 5
        build_str = "".join(['#'] * hashes + ['/']*slashes + ['-']*(10-slashes-hashes))
        build_str = '\r[' + build_str + ']' + f"   Iter {self.accum}/{self.total}   "
        if add_line is not None:
            format_addition = '\n' + add_line + "          " + LINE_UP
        else:
            format_addition = ''
        print(build_str, end=format_addition)
        
class TimeIt():
    def __init__(self, message=""):
        self.message = message
        
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        print(f"{self.message} {self.end - self.start:.2f} sec\n")
    
        
def append_tensor_to_npy(tensor, filename):
    array = tensor.detach().cpu().numpy()

    if os.path.exists(filename):
        existing = np.load(filename)
        array = np.concatenate([existing, array], axis=0)
        print(array.shape)

    np.save(filename, array)