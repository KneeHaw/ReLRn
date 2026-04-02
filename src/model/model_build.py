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

def print_num_params(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")
    
class topModel(nn.Module):
    def __init__(self, args, input_channels=3, embedding_dim=32):
        super().__init__()
        self.args=args
        print(args)
        self.sub_im_size = args.sub_im_size if args.model != "lr-svdinit" else args.im_size
        self.split_size = self.sub_im_size // args.embedding_dim
        
        self.lr_encoder = {"lr-svdinit": VQVAE_LRInit(args, self.split_size, input_channels, args.embedding_dim), 
                          "lr-fc": VQVAE_LRFC(args, self.split_size, input_channels, args.embedding_dim),
                          "lr-conv": VQVAE_LRCONV(args, self.split_size, input_channels, args.embedding_dim), 
                          "lr-trans": VQVAE_LowRank(args, self.split_size, input_channels, args.embedding_dim)
                         }[args.model]
        self.lr_vq = LRVQ(args, self.split_size, input_channels, args.embedding_dim)

        self.entropy_encoder = Transformer(2*args.n_hid, args.prior_dim, num_layers=2) # EntropyTrans(args, self.split_size, input_channels, embedding_dim)
        # self.entropy_vq = VQVAEQuantize(args.prior_num_emb, args.prior_dim)
        self.patch_trans = LowRankRefiner(args, input_channels, args.refine_dim, args.prior_dim, None)
        
        self.smooth_conv = nn.Sequential(*[ResidualBlock(input_channels, args.dec_scalar, args.k1)] * args.num_smooth_blocks)
        # self.smooth_conv = nn.Sequential(*[MobileNetBlock(input_channels, args.dec_scalar, args.k1)] * args.num_smooth_blocks)
    def forward(self, x, T):        
        ## Perform split1 if applicable
        if self.args.im_size > self.sub_im_size:
            x = patches_from_tensor(x, self.sub_im_size)

        ####
        z_t, z = self.lr_encoder(x)
        x_hat, latent_loss0, ind0, mask = self.lr_vq(z_t, T)
        ####
        z_u = self.entropy_encoder(z).permute(1, 0, 2)
        # z_u, latent_loss1, ind1 = self.entropy_vq(z_u)
        # print(x_hat.shape, z_u.shape)

        z_u = z_u.reshape(-1, z_u.shape[2])

        x_hat = self.patch_trans(x_hat, z_u)
        
        x_hat = rearrange(x_hat, "(b h w) in_c p1 p2 -> b in_c (h p1) (w p2)", 
                          p1 = self.args.embedding_dim, p2 = self.args.embedding_dim, 
                          h = self.split_size, w = self.split_size)

        
        if self.args.im_size > self.sub_im_size:
            x_hat = torch.cat(torch.chunk(x_hat, self.args.im_size // self.sub_im_size, 0), -2)
            x_hat = torch.cat(torch.chunk(x_hat, self.args.im_size // self.sub_im_size, 0), -1)
        
        ##### Smoothing convs
        # if self.args.smooth_conv:
        #     x_hat = self.smooth_conv(x_hat)
        else:
            raise ValueError("No sub-image patching... mistake?")
        x_hat = x_hat.clamp(0.0, 1.0) # clamp for expected range
        
        
        return x_hat, latent_loss0, ind0, mask # 
    
class EntropyTrans(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        self.embedding_dim=embedding_dim
        patch_dim = input_channels * embedding_dim ** 2
        
        self.embed_patches = EmbedPatches(split_size, embedding_dim, patch_dim, args.n_hid)
        
        ##### Encoding transformer
        self.entropy_transformer = Transformer(2*args.n_hid, 128, num_layers=2)
        
        ##### Vector quantization
        
    def forward(self, x):
        ##### Patch embeddings
        z = self.embed_patches(x)  
        
        ##### Encoding transformer
        z_r = self.entropy_transformer(z)  # -> (B, num_patches, enc_dim)
        
        return z_r

class VQVAE_LowRank(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        self.embedding_dim=embedding_dim
        patch_dim = input_channels * embedding_dim ** 2
        
        self.embed_patches = EmbedPatches(split_size, embedding_dim, patch_dim, args.n_hid)
        
        ##### Encoding transformer
        self.enc_dim = embedding_dim * args.iterations * (2*args.rank) * input_channels
        self.rank_transformer = Transformer(2*args.n_hid, self.enc_dim, num_layers=1 if args.n_hid == 64 else 2)   # h/w to 4, 4
        
        ##### Vector quantization
        
    def forward(self, x):
        ##### Patch embeddings
        z = self.embed_patches(x)  
        
        ##### Encoding transformer
        z_r = self.rank_transformer(z)  # -> (B, num_patches, enc_dim)
        
        return z_r, z


class VQVAE_LRInit(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        self.embedding_dim=embedding_dim
        self.split_size = split_size
        ##### Vector quantization
        self.quantizer = LRVQ(args, split_size, input_channels, embedding_dim)
        
    def forward(self, x):
        # input: (B, C(HW/(P^2)), 2*rank, emb_dim) 

        ##### Vector quantization
        y = x.reshape(x.shape[0], -1, self.embedding_dim)
        x_hat, latent_loss, ind = self.quantizer(y, self.split_size**2)

        return x_hat, latent_loss, ind
    
class VQVAE_LRFC(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w c) (p1 p2)", p1 = embedding_dim, p2 = embedding_dim),
            nn.LayerNorm(embedding_dim**2),
            nn.Linear(embedding_dim**2, 2*embedding_dim*args.rank),
            Rearrange("b s (r emb) -> b (s r) emb", r=2*args.rank, emb=embedding_dim)
        )
        
        self.quantizer = LRVQ(args, split_size, input_channels, embedding_dim)
    
    def forward(self, x):
            # input: (B, C, H, W) 
            z_r = self.to_patch_embedding(x)
            
            ##### Vector quantization
            x_hat, latent_loss, ind = self.quantizer(z_r)

            return x_hat, latent_loss, ind

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)

class VQVAE_LRCONV(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        tgt_hid_dim = (split_size ** 2) * 2*args.rank * embedding_dim * input_channels
        quant_rearrange = Rearrange("b (s r emb) -> b (s r) emb", r=2*args.rank, emb=embedding_dim)
        
        self.block1 = nn.Sequential(nn.Conv2d(3, 64, 7, 2), nn.ReLU(), nn.MaxPool2d(2, 2), nn.ReLU())
        
        self.block2 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        self.block3 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        
        self.block4 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU())
        self.shortcut1 = LambdaLayer(lambda x: F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 128//4, 128//4),
                                                        "constant", 0))
        self.block5 = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU())
        
        self.block6 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU())
        self.shortcut2 = LambdaLayer(lambda x: F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 256//4, 256//4),
                                                        "constant", 0))
        self.block7 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU())
        
        self.block8 = nn.Sequential(nn.Conv2d(256, 512, 3, 2, 1), nn.ReLU(), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU())
        self.shortcut3 = LambdaLayer(lambda x: F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 512//4, 512//4),
                                                        "constant", 0))
        self.block9 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU())
        
        self.block10 = nn.Sequential(nn.AvgPool2d(2, 2), nn.Flatten(), nn.Linear(512, tgt_hid_dim), quant_rearrange)
        
        
        
        self.quantizer = LRVQ(args, split_size, input_channels, embedding_dim)
    
    def forward(self, x):
            # input: (B, C, H, W) 
            y = self.block1(x)
            y = self.block2(y) + y
            y = self.block3(y) + y
            y = self.block4(y) + self.shortcut1(y)
            y = self.block5(y) + y
            y = self.block6(y) + self.shortcut2(y)
            y = self.block7(y) + y
            y = self.block8(y) + self.shortcut3(y)
            y = self.block9(y) + y
            y = self.block10(y)
            
            ##### Vector quantization
            x_hat, latent_loss, ind = self.quantizer(y)

            return x_hat, latent_loss, ind
    