import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Optional

@dataclass
class DeepseekV3Config:
    vocab_size: int = 129280
    hidden_size: int = 7168
    num_hidden_layers: int = 61
    num_attention_heads: int = 128
    # MLA Params
    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    # MoE Params
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2048
    rms_norm_eps: float = 1e-6

class DeepseekV3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class MLA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        
        # Compression Projections
        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * (self.v_head_dim + self.qk_rope_head_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, config.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_b_proj = nn.Linear(config.kv_lora_rank, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)

    def forward(self, x, rope_embeds):
        B, T, C = x.shape
        # Query Latent
        q = self.q_b_proj(self.q_a_proj(x)).view(B, T, self.num_heads, -1)
        q_content, q_rope = q.split([self.v_head_dim, self.qk_rope_head_dim], dim=-1)
        
        # KV Latent (MQA style compression)
        kv_latent = self.kv_a_proj_with_mqa(x)
        kv_c, k_rope = kv_latent.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        v_content = self.kv_b_proj(kv_c).view(B, T, self.num_heads, self.v_head_dim)
        k_content = v_content # Simplified view: keys/values reconstructed from same latent

        # Apply RoPE to the specialized rope parts
        q_rope = apply_rope(q_rope, rope_embeds)
        k_rope = apply_rope(k_rope.unsqueeze(2), rope_embeds)

        # Matmul (Content + RoPE)
        attn = (q_content @ k_content.transpose(-2, -1)) + (q_rope @ k_rope.transpose(-2, -1))
        attn = F.softmax(attn * (self.v_head_dim + self.qk_rope_head_dim)**-0.5, dim=-1)
        
        return self.o_proj((attn @ v_content).transpose(1, 2).reshape(B, T, -1))

class DeepseekV3MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.n_routed_experts, bias=False)
        self.experts = nn.ModuleList([DeepseekV3MLP(config, config.moe_intermediate_size) for _ in range(config.n_routed_experts)])
        self.shared_experts = DeepseekV3MLP(config, config.moe_intermediate_size * config.n_shared_experts)
        self.top_k = config.num_experts_per_tok

    def forward(self, x):
        identity = x
        routing_logits = self.gate(x)
        weights, indices = torch.topk(routing_logits, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        
        combined_output = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_outputs = torch.stack([self.experts[idx](x) for idx in indices[:, :, i]]) # Note: Simplified for brevity
            combined_output += weights[:, :, i:i+1] * expert_outputs
            
        return combined_output + self.shared_experts(x)

class DeepseekV3MLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        inter = intermediate_size or config.hidden_size * 4
        self.gate_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class DeepseekV3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = MLA(config)
        self.mlp = DeepseekV3MoE(config) if layer_idx > 0 else DeepseekV3MLP(config)
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size)

    def forward(self, x, rope_embeds):
        x = x + self.self_attn(self.input_layernorm(x), rope_embeds)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

class DeepseekV3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DeepseekV3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = DeepseekV3RMSNorm(config.hidden_size)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        rope_embeds = None # Simplified: In reality, precompute Cos/Sin for q_rope/k_rope
        for layer in self.layers:
            x = layer(x, rope_embeds)
        return self.norm(x)

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs) # returns complex numbers

def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor):
    # x shape: (B, T, H, D). D must be even.
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis[:x.shape[1], :].view(1, x.shape[1], 1, -1)
    x_rotated = torch.view_as_real(x_complex * freqs_cis).flatten(3)
    return x_rotated.type_as(x)

