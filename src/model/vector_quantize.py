import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from einops import rearrange
from src.model.rank_reconstruct import reconstruct
from src.model.blocks import SigmoidMask

from src.utils import append_tensor_to_npy
import random

class LRVQ(nn.Module):
    def __init__(self, args, split_size, input_channels=3, embedding_dim=16):
        super().__init__()
        self.args = args
        self.in_c = input_channels
        self.embedding_dim = embedding_dim
        self.split_size = split_size
        self.enc_dim = embedding_dim * args.iterations * (2*args.rank) * input_channels
        ##### Vector quantization
        self.quantizer = VQVAEQuantize(args.num_embeddings, embedding_dim)
        
        self.mask = SigmoidMask(embedding_dim * input_channels)
        
    def forward(self, x, T):
        ##### Vector quantization
        s_x = x.size(1)
        
        z_q = rearrange(x, "b s (enc_emb emb) -> b (s enc_emb) emb", s = s_x, 
                        emb = self.embedding_dim, enc_emb = self.enc_dim // self.embedding_dim)
        
        z_q, latent_loss, ind = self.quantizer(z_q)  # Map vectors to their nearest size
        
        z_q = rearrange(z_q, "b (s iter rank inc) emb -> b s (iter inc rank) emb", s = s_x, iter = self.args.iterations,
                        rank = 2*self.args.rank, inc = self.in_c, emb = self.embedding_dim)
      
        ##### Low-Rank Reconstruction
        # mask = self.mask(z_q.transpose(2, 3), T).transpose(2, 3)
        # z_q = (z_q * mask)
        z_q = rearrange(z_q, "b s (iter inc rank) emb -> (b s) (iter inc) rank emb", iter = self.args.iterations,
                        rank = 2*self.args.rank, inc = self.in_c, emb = self.embedding_dim)
        x_hat = reconstruct(z_q, self.args.iterations, self.args.rank, self.in_c)
        
        return x_hat, latent_loss, ind, torch.tensor(0.0)
    
    
class VQVAEQuantize(nn.Module):
    """
    Neural Discrete Representation Learning, van den Oord et al. 2017
    https://arxiv.org/abs/1711.00937

    Follows the original DeepMind implementation
    https://github.com/deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py
    https://github.com/deepmind/sonnet/blob/v2/examples/vqvae_example.ipynb
    """
    def __init__(self, n_embed, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_embed = n_embed
        self.kld_scale = 10.0
        self.embed = nn.Embedding(n_embed, embedding_dim)
        init.kaiming_uniform_(self.embed.weight)
        self.test = True

    def forward(self, z):
        B, C, D = z.size() 
        assert D == self.embedding_dim, print("D vs emb dim: ", D, self.embedding_dim)
        z_flat = z.reshape(-1, D)
        
        # if random.random() < 0.1:
        #     if self.test:
        #         torch.save(self.embed.weight, "./temp_data/svd16_codebook.pt")
        #         self.test = False
        #     append_tensor_to_npy(z_flat, "./temp_data/svd16_vectors.npy")

        dist = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.embed.weight.t()
            + self.embed.weight.pow(2).sum(1, keepdim=True).t()
        )
        _, ind = (-dist).max(1)
        ind = ind.view(B, C)

        # vector quantization cost that trains the embedding vectors
        z_q = self.embed_code(ind) # (B, H, W, C)
        commitment_cost = 0.25
        diff = commitment_cost * (z_q.detach() - z).pow(2).mean() + (z_q - z.detach()).pow(2).mean()
        diff *= self.kld_scale

        z_q = z + (z_q - z).detach() # noop in forward pass, straight-through gradient estimator in backward pass
        return z_q, diff, ind

    def embed_code(self, embed_id):
        return F.embedding(embed_id, self.embed.weight)