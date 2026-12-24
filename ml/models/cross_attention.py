import torch
import torch.nn as nn

A_COLS, B_COLS_BASE, B_COLS_WITH_CTX, C_COLS = slice(0, 8), slice(8, 18), slice(8, 27), slice(18, 27)


class CrossBlock(nn.Module):
    """Queries come from one stream, keys and values from the other. Residual + LayerNorm + FFN."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv):
        a, _ = self.attn(q, kv, kv, need_weights=False)
        h = self.norm1(q + self.drop(a))
        return self.norm2(h + self.drop(self.ff(h)))


class CrossAttentionNet(nn.Module):
    def __init__(self, d=32, heads=4, dropout=0.2, seq_len=72, cross=True, ctx_in_seq=False):
        super().__init__()
        self.cross, self.b_cols = cross, (B_COLS_WITH_CTX if ctx_in_seq else B_COLS_BASE)
        n_a, n_b = 8, (19 if ctx_in_seq else 10)
        self.proj_a, self.proj_b = nn.Linear(n_a, d), nn.Linear(n_b, d)
        self.pos_a = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        self.pos_b = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        enc = lambda: nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True)
        self.enc_a, self.enc_b = enc(), enc()
        if cross:
            self.a_asks_b, self.b_asks_a = CrossBlock(d, heads, dropout), CrossBlock(d, heads, dropout)
        self.ctx = nn.Sequential(nn.Linear(9, 16), nn.ReLU())
        self.fused_dim = 2 * d + 16 + 1
        self.head = nn.Sequential(nn.Linear(self.fused_dim, 32), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(32, 1))

    def forward(self, x, delta):                                  # x (B,72,27), delta (B,1)
        ea = self.enc_a(self.proj_a(x[:, :, A_COLS]) + self.pos_a)             # (B,72,d)
        eb = self.enc_b(self.proj_b(x[:, :, self.b_cols]) + self.pos_b)        # (B,72,d)
        if self.cross:                              # both use the ORIGINAL encodings
            xa, xb = self.a_asks_b(ea, eb), self.b_asks_a(eb, ea)
        else:
            xa, xb = ea, eb
        z = torch.cat([xa.mean(1), xb.mean(1), self.ctx(x[:, -1, C_COLS]), delta], dim=1)   # (B,81)
        return self.head(z)                                       # logit, no sigmoid