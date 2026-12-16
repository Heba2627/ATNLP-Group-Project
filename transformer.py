import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim=512, num_heads=8, dropout=0.1):
        super().__init__()

        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.linear_out = nn.Linear(emb_dim, emb_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_length, emb_dim = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        key_out = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.tril(torch.ones(seq_length, seq_length, dtype=torch.bool, device=x.device))
        key_out = key_out.masked_fill(~causal_mask, float("-inf"))
        if mask is not None:
            key_out = key_out.masked_fill(mask == 0, float("-inf"))

        attn_probs = F.softmax(key_out, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        output = torch.matmul(attn_probs, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_length, emb_dim)
        output = self.linear_out(output)
        output = self.resid_dropout(output)

        return output


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(emb_dim, num_heads, dropout)
        hidden_dim = 4 * emb_dim
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, emb_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(emb_dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(emb_dim, eps=1e-5)

    def forward(self, x, mask=None):
        attn_output = self.mha(self.norm1(x), mask)
        x = x + attn_output
        ffn_output = self.ffn(self.norm2(x))
        x = x + ffn_output
        return x


class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size=8000,
        emb_dim=768,
        num_layers=12,
        num_heads=12,
        dropout=0.1,
        max_len=1024,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(max_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([TransformerBlock(emb_dim, num_heads, dropout) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(emb_dim, eps=1e-5)
        self.output_layer = nn.Linear(emb_dim, vocab_size, bias=False)

        initialize_gpt2_weights(self)
        self.output_layer.weight = self.token_embedding.weight

    def forward(self, x, mask=None):
        token_embeddings = self.token_embedding(x)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = token_embeddings + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.layers:
            x = block(x, mask)
        x = self.ln_f(x)
        x = self.output_layer(x)
        return x


def initialize_gpt2_weights(model):
    def initialize_module(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    model.apply(initialize_module)

    # two residual branches per transformer block
    residual_std = 0.02 / math.sqrt(2 * len(model.layers))
    for layer in model.layers:
        nn.init.normal_(layer.mha.linear_out.weight, mean=0.0, std=residual_std)
        nn.init.normal_(layer.ffn[2].weight, mean=0.0, std=residual_std)
