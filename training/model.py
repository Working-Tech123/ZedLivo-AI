from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class ModelConfig:
    vocab_size: int = 258  # 256 UTF-8 bytes + BOS + EOS
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1
    def validate(self) -> None:
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.vocab_size < 258:
            raise ValueError("vocab_size must include byte values and BOS/EOS")
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer; training data creates language competence."""
    bos_id, eos_id, vocab_size = 256, 257, 258
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        return [self.bos_id, *ids, self.eos_id] if add_special_tokens else ids
    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i <= 255).decode("utf-8", errors="replace")

class CausalSelfAttention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.n_head = c.n_head
        self.head_dim = c.n_embd // c.n_head
        self.qkv = nn.Linear(c.n_embd, 3*c.n_embd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.dropout = c.dropout
        self.resid_dropout = nn.Dropout(c.dropout)
    def forward(self, x):
        b,t,ch = x.shape
        q,k,v = self.qkv(x).split(ch, dim=2)
        q = q.view(b,t,self.n_head,self.head_dim).transpose(1,2)
        k = k.view(b,t,self.n_head,self.head_dim).transpose(1,2)
        v = v.view(b,t,self.n_head,self.head_dim).transpose(1,2)
        y = F.scaled_dot_product_attention(q,k,v,dropout_p=self.dropout if self.training else 0.0,is_causal=True)
        y = y.transpose(1,2).contiguous().view(b,t,ch)
        return self.resid_dropout(self.proj(y))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.ln1=nn.LayerNorm(c.n_embd); self.attn=CausalSelfAttention(c)
        self.ln2=nn.LayerNorm(c.n_embd)
        self.mlp=nn.Sequential(nn.Linear(c.n_embd,4*c.n_embd),nn.GELU(),nn.Linear(4*c.n_embd,c.n_embd),nn.Dropout(c.dropout))
    def forward(self,x):
        x=x+self.attn(self.ln1(x))
        return x+self.mlp(self.ln2(x))

class ZedLivoLM(nn.Module):
    """A small decoder-only Transformer with randomly initialized parameters."""
    def __init__(self,c: ModelConfig):
        super().__init__(); c.validate(); self.config=c
        self.token_embedding=nn.Embedding(c.vocab_size,c.n_embd)
        self.position_embedding=nn.Embedding(c.block_size,c.n_embd)
        self.dropout=nn.Dropout(c.dropout)
        self.blocks=nn.Sequential(*[Block(c) for _ in range(c.n_layer)])
        self.final_norm=nn.LayerNorm(c.n_embd)
        self.lm_head=nn.Linear(c.n_embd,c.vocab_size,bias=False)
        self.lm_head.weight=self.token_embedding.weight
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(m):
        if isinstance(m,nn.Linear):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m,nn.Embedding):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)
    def forward(self,input_ids,targets=None):
        b,t=input_ids.shape
        if t>self.config.block_size: raise ValueError("Input exceeds block_size")
        pos=torch.arange(t,device=input_ids.device)
        x=self.dropout(self.token_embedding(input_ids)+self.position_embedding(pos)[None,:,:])
        x=self.final_norm(self.blocks(x)); logits=self.lm_head(x); loss=None
        if targets is not None: loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
        return logits,loss
    @torch.no_grad()
    def generate(self,input_ids,max_new_tokens=160,temperature=0.8,top_k=50):
        self.eval()
        for _ in range(max_new_tokens):
            logits,_=self(input_ids[:,-self.config.block_size:])
            next_logits=logits[:,-1,:]/max(temperature,1e-5)
            if top_k:
                k=min(top_k,next_logits.size(-1))
                cutoff=torch.topk(next_logits,k).values[:,-1,None]
                next_logits=next_logits.masked_fill(next_logits<cutoff,float("-inf"))
            next_token=torch.multinomial(F.softmax(next_logits,dim=-1),1)
            input_ids=torch.cat((input_ids,next_token),dim=1)
        return input_ids

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
