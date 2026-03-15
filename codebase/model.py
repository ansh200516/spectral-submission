from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class FourierTimeEmbedding(nn.Module):
    def __init__(self, fourier_dim: int, include_raw_time: bool = True) -> None:
        super().__init__()
        self.fourier_dim = fourier_dim
        self.include_raw_time = include_raw_time

        # Learnable frequencies provide flexible spectral inductive bias.
        init_freqs = torch.linspace(1.0, 64.0, steps=fourier_dim)
        self.freqs = nn.Parameter(init_freqs)

    @property
    def output_dim(self) -> int:
        base = self.fourier_dim * 2
        return base + (1 if self.include_raw_time else 0)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B, L], normalized to [0, 1]
        angle = 2.0 * torch.pi * t.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        sin_part = torch.sin(angle)
        cos_part = torch.cos(angle)
        features = torch.cat([sin_part, cos_part], dim=-1)
        if self.include_raw_time:
            features = torch.cat([t.unsqueeze(-1), features], dim=-1)
        return features


class CrossSelfDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

        ffn_dim = hidden_dim * 4
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        target_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Cross-attention: target queries attend over context memory.
        cross_out, _ = self.cross_attn(
            query=x,
            key=memory,
            value=memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + cross_out)

        # Self-attention over targets to encourage global target consistency.
        self_out, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=target_key_padding_mask,
            need_weights=False,
        )
        x = self.norm2(x + self_out)

        x = self.norm3(x + self.ffn(x))
        return x


@dataclass
class SpectralBridgeConfig:
    hidden_dim: int = 256
    fourier_dim: int = 64
    num_heads: int = 8
    num_enc_layers: int = 4
    num_dec_layers: int = 4
    dropout: float = 0.1
    use_gradient_checkpointing: bool = False


class SpectralBridgeNet(nn.Module):
    def __init__(self, config: SpectralBridgeConfig) -> None:
        super().__init__()
        self.config = config
        self.use_gradient_checkpointing = config.use_gradient_checkpointing

        self.time_embed_ctx = FourierTimeEmbedding(config.fourier_dim, include_raw_time=True)
        self.time_embed_tgt = FourierTimeEmbedding(config.fourier_dim, include_raw_time=True)

        self.ctx_in_proj = nn.Sequential(
            nn.Linear(self.time_embed_ctx.output_dim + 1, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.tgt_in_proj = nn.Sequential(
            nn.Linear(self.time_embed_tgt.output_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_enc_layers)

        self.decoder_layers = nn.ModuleList(
            [
                CrossSelfDecoderLayer(
                    hidden_dim=config.hidden_dim,
                    num_heads=config.num_heads,
                    dropout=config.dropout,
                )
                for _ in range(config.num_dec_layers)
            ]
        )

        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def _run_encoder(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def _run_decoder_layer(
        self,
        layer: CrossSelfDecoderLayer,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor],
        target_key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return layer(
            x,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
            target_key_padding_mask=target_key_padding_mask,
        )

    def forward(
        self,
        ctx_times: torch.Tensor,
        ctx_values: torch.Tensor,
        tgt_times: torch.Tensor,
        ctx_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Context tokenization: [time features || value].
        ctx_time_feat = self.time_embed_ctx(ctx_times)
        ctx_tokens = torch.cat([ctx_time_feat, ctx_values.unsqueeze(-1)], dim=-1)
        ctx_tokens = self.ctx_in_proj(ctx_tokens)

        # Encode context set.
        memory = self._run_encoder(ctx_tokens, src_key_padding_mask=ctx_key_padding_mask)

        # Target queries built from time only.
        tgt_tokens = self.tgt_in_proj(self.time_embed_tgt(tgt_times))

        x = tgt_tokens
        for layer in self.decoder_layers:
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(
                    self._run_decoder_layer,
                    layer,
                    x,
                    memory,
                    ctx_key_padding_mask,
                    tgt_key_padding_mask,
                    use_reentrant=False,
                )
            else:
                x = layer(
                    x,
                    memory=memory,
                    memory_key_padding_mask=ctx_key_padding_mask,
                    target_key_padding_mask=tgt_key_padding_mask,
                )

        pred = self.head(x).squeeze(-1)

        # Zero-out padded targets for cleaner downstream masking.
        if tgt_key_padding_mask is not None:
            pred = pred.masked_fill(tgt_key_padding_mask, 0.0)
        return pred

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    d_model: int = 256
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    ff_mult: int = 4
    dropout: float = 0.1
    n_fourier_freqs: int = 64
    min_cycles: float = 0.5
    max_cycles: float = 50.0


class FourierFeatureEncoder(nn.Module):
    def __init__(
        self,
        n_fourier_freqs: int,
        min_cycles: float = 0.5,
        max_cycles: float = 50.0,
    ) -> None:
        super().__init__()
        if n_fourier_freqs < 1:
            raise ValueError("n_fourier_freqs must be >= 1")
        if min_cycles <= 0 or max_cycles <= 0 or max_cycles < min_cycles:
            raise ValueError("Invalid Fourier frequency range")

        freqs = torch.logspace(
            math.log10(min_cycles),
            math.log10(max_cycles),
            steps=n_fourier_freqs,
        )
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return 1 + 2 * self.freqs.numel()

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        # t_norm is in [0, 1], shape: (B, N)
        t = t_norm.unsqueeze(-1)
        angles = 2.0 * math.pi * t * self.freqs
        sin_term = torch.sin(angles)
        cos_term = torch.cos(angles)
        return torch.cat([t, sin_term, cos_term], dim=-1)


class SpectralNeuralProcess(nn.Module):
    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.d_model % self.cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.fourier = FourierFeatureEncoder(
            n_fourier_freqs=self.cfg.n_fourier_freqs,
            min_cycles=self.cfg.min_cycles,
            max_cycles=self.cfg.max_cycles,
        )

        ctx_in_dim = self.fourier.out_dim + 1
        tgt_in_dim = self.fourier.out_dim

        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_in_dim, self.cfg.d_model),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
        )
        self.tgt_proj = nn.Sequential(
            nn.Linear(tgt_in_dim, self.cfg.d_model),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_model * self.cfg.ff_mult,
            dropout=self.cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.cfg.n_encoder_layers,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_model * self.cfg.ff_mult,
            dropout=self.cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=self.cfg.n_decoder_layers,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model),
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.d_model, 1),
        )

    def forward(
        self,
        ctx_t_ms: torch.Tensor,
        ctx_y: torch.Tensor,
        tgt_t_ms: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Inputs:
        # ctx_t_ms: (B, Nc), ctx_y: (B, Nc), tgt_t_ms: (B, Nt)
        # Output:
        # pred_y: (B, Nt)
        ctx_t_norm = (ctx_t_ms.float() - 1.0) / 99.0
        tgt_t_norm = (tgt_t_ms.float() - 1.0) / 99.0

        ctx_pos = self.fourier(ctx_t_norm)
        tgt_pos = self.fourier(tgt_t_norm)

        ctx_in = torch.cat([ctx_pos, ctx_y.unsqueeze(-1).float()], dim=-1)
        ctx_tokens = self.ctx_proj(ctx_in)
        tgt_tokens = self.tgt_proj(tgt_pos)

        memory = self.encoder(
            ctx_tokens,
            src_key_padding_mask=ctx_padding_mask,
        )
        decoded = self.decoder(
            tgt=tgt_tokens,
            memory=memory,
            memory_key_padding_mask=ctx_padding_mask,
        )
        pred = self.head(decoded).squeeze(-1)
        return pred
