"""
The critical quantization layers that we sandwich in the middle of the autoencoder
(between the encoder and decoder) that force the representation through a categorical
variable bottleneck and use various tricks (softening / straight-through estimators)
to backpropagate through the sampling process.
"""

import torch
from torch import nn, einsum
import torch.nn.functional as F
import torch.nn.init as init
from scipy.cluster.vq import kmeans2
import time

# -----------------------------------------------------------------------------
def rank_rep(input_tensor, rank):
    U, S, V = torch.linalg.svd(input_tensor.squeeze())
    Um = U[:, :rank]
    Sm = S[:rank]
    Vm = V[:rank, :]
    Wr_a = Um.transpose(0, 1)
    Wr_b = torch.diag(Sm) @ Vm
    return Wr_a, Wr_b


def init_svd_vectors(empty_weight, rank):
    from main import args
    from src.data_loaders import get_loaders
    from main import worker_init_fn
    import random
    train_loader, _ = get_loaders(args.dataset, 1, args.workers, worker_init_fn)
    num_images = len(train_loader)
    num_vectors = empty_weight.size()[0]
    vector_len = empty_weight.size()[1]
    rank= max(min(rank, 16), 4)  # Place sampled rank between 4 and 16
    needed_samples = int(num_vectors / (2 * rank))
    saved_lr_svds = []
    start = time.time()
    i= 0
    for (target, _) in train_loader:
        if args.dataset != "MNIST":
            targets = torch.split(target.squeeze(), 1, 0)
        else:
            targets = [target]
        for target in targets:
            Wr_a, Wr_b = rank_rep(target, rank)
            assert (Wr_a.size()[0] == Wr_b.size()[0] == rank)
            assert (Wr_a.size()[1] == Wr_b.size()[1] == vector_len)
            saved_lr_svds.extend([Wr_a, Wr_b])
            i += 1
            if i == needed_samples: 
                flag = True 
                break
            else: flag = False
        if flag:
            break
        
            
    filled_weight = torch.concat(saved_lr_svds, dim=0)
    
    print(f"Codebook initialized using training SVD data | took {time.time()-start:.2f} seconds")
    return empty_weight.data.copy_(filled_weight)
    
"""
Code here is sampled from Andrej Karpathy's adaptation of Deepmind's VQVAE
for Sonnet models. 

- See https://github.com/karpathy/deep-vector-quantization/tree/main
"""
class VQVAEQuantize(nn.Module):
    """
    Neural Discrete Representation Learning, van den Oord et al. 2017
    https://arxiv.org/abs/1711.00937

    Follows the original DeepMind implementation
    https://github.com/deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py
    https://github.com/deepmind/sonnet/blob/v2/examples/vqvae_example.ipynb
    """
    def __init__(self, num_hiddens, n_embed, embedding_dim, rank):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.n_embed = n_embed

        self.kld_scale = 10.0

        self.embed = nn.Embedding(n_embed, embedding_dim)
        # init_svd_vectors(self.embed.weight, rank)
        init.kaiming_uniform_(self.embed.weight)
        # self.register_buffer('data_initialized', torch.zeros(1))

    def forward(self, z):
        B, I, R, D = z.size() # batch, iter, rank, dim

        # flatten out space, so (B, C, H, W) -> (B*H*W, C)
        z_flat = z.reshape(-1, self.embedding_dim)
            
        dist = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.embed.weight.t()
            + self.embed.weight.pow(2).sum(1, keepdim=True).t()
        )
        _, ind = (-dist).max(1)
        ind = ind.view(B, I, R)

        # vector quantization cost that trains the embedding vectors
        z_q = self.embed_code(ind) # (B, H, W, C)
        commitment_cost = 0.25
        diff = commitment_cost * (z_q.detach() - z).pow(2).mean() + (z_q - z.detach()).pow(2).mean()
        diff *= self.kld_scale

        z_q = z + (z_q - z).detach() # noop in forward pass, straight-through gradient estimator in backward pass
        return z_q, diff, ind

    def embed_code(self, embed_id):
        return F.embedding(embed_id, self.embed.weight)
