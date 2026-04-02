import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange


class Transformer(nn.Module):
    """
    A general Transformer model designed to process data that's already positionally embedded.
    """
    def __init__(self,
                 input_channels: int,
                 transformer_output_channels: int, # Output channels from the transformer block
                 num_heads: int = 8,
                 num_layers: int = 2,
                 dim_feedforward: int = 2048, # Dimension of the feedforward network model in TransformerEncoderLayer
                 dropout: float = 0.1):      # Dropout value
        """
        Args:
            input_channels (int): The number of channels in the input tensor
            num_heads (int): The number of attention heads in the Transformer's multi-head attention mechanism.
                             `input_channels` must be divisible by `num_heads`.
            num_layers (int): The number of Transformer Encoder layers to stack.
            transformer_output_channels (int): The desired number of channels in the output tensor
                                               *after* the Transformer Encoder.
            dim_feedforward (int): The dimension of the feedforward network model in the
                                   TransformerEncoderLayer. Defaults to 2048.
            dropout (float): The dropout value for the TransformerEncoderLayer. Defaults to 0.1.
        """
        super().__init__()

        # d_model is the dimension of the input features for the Transformer.
        self.d_model = input_channels
        self.transformer_output_channels = transformer_output_channels

        # Validate that d_model is divisible by num_heads, a requirement for multi-head attention.
        if self.d_model % num_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by num_heads ({num_heads})")

        #    nn.TransformerEncoderLayer represents a single block of self-attention
        #    and feed-forward networks.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False # PyTorch's Transformer modules typically expect (sequence_length, batch_size, d_model)
                              # by default. We will handle the permutation in the forward pass.
        )
        # nn.TransformerEncoder stacks multiple encoder_layer instances.
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_projection = nn.Identity() # Default to no-op if channels are the same
        if self.d_model != transformer_output_channels:
            self.output_projection = nn.Linear(self.d_model, self.transformer_output_channels)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the SpatialTransformer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_channels, height, width).
                              Example: (batch_size, 512, 8, 8).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, height, width, transformer_output_channels).
                          Example: (batch_size, 8, 8, 512) or (batch_size, 8, 8, 256).
        """
        # Permute (B, Seq_Len, d_model) -> (Seq_Len, B, d_model)
        x = x.permute(1, 0, 2)

        # Pass through the Transformer Encoder.
        transformer_output = self.transformer_encoder(x)

        # Apply output projection if transformer_output_channels is different
        # Output dim is (Seq_Len, B, d_model)
        projected_output = self.output_projection(transformer_output)

        return projected_output


class EmbedPatches(nn.Module):
    def __init__(self, split_size, embedding_dim, patch_dim, n_hid):
        super().__init__()
        print(f"Patches = {split_size} ({embedding_dim}, {embedding_dim})")
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1 = embedding_dim, p2 = embedding_dim),
            # nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, 2*n_hid),   
            # nn.LayerNorm(2*n_hid),
        )

        self.pos_embedding = self.posemb_sincos_2d(
            h = split_size,
            w = split_size,
            dim = 2*n_hid,
        ) 
        
    @staticmethod
    def posemb_sincos_2d(h, w, dim, temperature: int = 10000, dtype = torch.float32):
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"
        omega = torch.arange(dim // 4) / (dim // 4 - 1)
        omega = 1.0 / (temperature ** omega)

        y = y.flatten()[:, None] * omega[None, :]
        x = x.flatten()[:, None] * omega[None, :]
        pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
        return pe.type(dtype)

    @staticmethod
    def add_b_to_a(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Adds elements of B to A such that each element of B corresponds
        to a block of A elements (e.g., 4×4 mapping when sqrt(len(A)/len(B)) = 4).

        Both A and B are assumed to be 1D tensors.

        Example:
            A: length 4096  -> 64×64
            B: length 256   -> 16×16
        """
        # Infer the 2D sizes
        size_a = int(A.numel() ** 0.5)
        size_b = int(B.numel() ** 0.5)

        # print(A.size(), B.size())
        assert size_a % size_b == 0, "A's size must be evenly divisible by B's size"

        block = size_a // size_b  # how many A elements per B element along one dim

        # Reshape into 2D
        A2 = A.view(size_a, size_a)
        B2 = B.view(size_b, size_b)

        # Expand B to A's size via nearest neighbor upsampling
        B_up = B2.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)

        # Add and flatten back
        A_out = A2 + B_up
        return A_out.flatten()

    def forward(self, x):
        # print(x.shape)
        patches = self.to_patch_embedding(x)
        pos_patches = patches + self.pos_embedding.to(patches.device)
        return pos_patches