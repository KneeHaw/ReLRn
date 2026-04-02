import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from src.model.vector_quantize import LRVQ, VQVAEQuantize
from src.model.enc_transformer import Transformer, EmbedPatches
from src.model.decoder import LowRankRefiner
from src.model.patch_utils import *
from src.model.smoothing_blocks import *
from src.model.blocks import * 


class ReLRN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        
        self.stem_proj = stem(args)
        self.lr_enc = lr_path(args)
        self.detail_enc = salient_path(args)
        
    def forward(self, x):
        features = self.stem_proj(x)
        z_lr = self.lr_enc(features)
        z_detail, detail_mask = self.detail_enc(features)
        
        
        print(z_lr.shape, z_detail.shape)
        return z_detail


class stem(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.conv1 = nn.Conv2D(args.in_c, 64, 3, 1, 1)
        self.resblk = ResidualBlock(64, 1, 3)
        
    def forward(self, x):
        y = self.conv1(x)
        y = self.resblk(y)
        return y

class lr_path(nn.Module):
    def __init__(self, args):
        super().__init__()
        D = args.embeddng_dim
        self.patchify = Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1 = D, p2 = D)
        
    def forward(self, x):
        y = self.patchify(x)
    
        
class salient_path(nn.Module):
    def __init__(self, args):
        super().__init__()
        # self.downsample = nn.Conv2d(64, 64, 4, 2, 0)
        self.saliency_mask = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid() # Produces 0.0 to 1.0 mask
        )
        self.detail_compressor = nn.Conv2d(64, 64, kernel_size=1)
        
    def forward(self, x):
        mask = self.saliency_mask(x)
        y = self.detail_compressor(x) * mask # Sparsify the detail
        
        return y, mask
        
        
        
        