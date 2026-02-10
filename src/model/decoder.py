import torch
import torch.nn as nn
import torch.nn.functional as F

class LowRankLinear(nn.Module):
    """
    Implements W = A @ B^T
    where rank << min(in_dim, out_dim)
    """
    def __init__(self, in_dim, out_dim, rank):
        super().__init__()
        self.A = nn.Parameter(torch.randn(in_dim, rank) * 0.02)
        self.B = nn.Parameter(torch.randn(out_dim, rank) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        # x: (..., in_dim)
        W = self.A @ self.B.T  # (in_dim, out_dim)
        return x @ W + self.bias
    
    
class LowRankCrossAttention(nn.Module):
    def __init__(self, dim, z_dim=128, num_heads=4, rank=32):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Low-rank projections
        # self.q_proj = LowRankLinear(dim, dim, rank)
        # self.k_proj = LowRankLinear(dim, dim, rank)
        # self.v_proj = LowRankLinear(dim, dim, rank)
        # self.out_proj = LowRankLinear(dim, dim, rank)

        # Regular Projections
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        
        # Expand z into tokens
        self.z_mlp = nn.Sequential(
            nn.Linear(z_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 4)  # 4 tokens
        )

    def forward(self, x, z):
        """
        x: (B, C, H, W)
        z: (B, z_dim)
        """

        B, C, H, W = x.shape
        N = H * W

        # Flatten spatial
        x_flat = x.view(B, C, N).permute(0, 2, 1)  # (B, N, C)

        # Expand z into tokens
        z_tokens = self.z_mlp(z)  # (B, 4*dim)
        z_tokens = z_tokens.view(B, 4, C)  # (B, T=4, C)

        # Project
        Q = self.q_proj(x_flat)
        K = self.k_proj(z_tokens)
        V = self.v_proj(z_tokens)

        # Reshape heads
        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, 4, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, 4, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, V)

        # Merge heads
        out = out.transpose(1, 2).contiguous().view(B, N, C)

        out = self.out_proj(out)

        # Restore spatial
        out = out.permute(0, 2, 1).view(B, C, H, W)

        return x + out  # residual refinement
    
    
class RefinementBlock(nn.Module):
    def __init__(self, dim, z_dim=128, rank=32):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, dim)
        self.attn = LowRankCrossAttention(dim, z_dim, rank=rank)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, dim)

    def forward(self, x, z):
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = F.gelu(x)

        x = self.attn(x, z)

        x = self.conv2(x)
        x = self.norm2(x)
        x = F.gelu(x)

        return x + residual
    

class LowRankRefiner(nn.Module):
    def __init__(self, in_channels=3, base_dim=64, z_dim=128, rank=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_dim, base_dim, 3, padding=1),
            nn.GELU()
        )

        self.refine1 = RefinementBlock(base_dim, z_dim, rank)
        self.refine2 = RefinementBlock(base_dim, z_dim, rank)
        self.refine3 = RefinementBlock(base_dim, z_dim, rank)

        self.decoder = nn.Sequential(
            nn.Conv2d(base_dim, base_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_dim, in_channels, 3, padding=1)
        )

    def forward(self, x_tilde, z):
        x = self.encoder(x_tilde)

        x = self.refine1(x, z)
        x = self.refine2(x, z)
        x = self.refine3(x, z)

        x = self.decoder(x)

        return x_tilde + x  # residual refinement
