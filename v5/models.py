"""Identical token-policy architecture for scratch, interpreter and Qwen training."""
import torch
from torch import nn

from .dsl import MAX_TOKENS,VOCAB
from .physics import HISTORY
from .semantics import NTASK

class FormalEncoder(nn.Module):
    def __init__(self,width,layers):
        super().__init__()
        self.symbol=nn.Embedding(len(VOCAB),width,padding_idx=0)
        self.number=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.position=nn.Parameter(torch.randn(MAX_TOKENS,width)*.025)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(width,4,width*4,dropout=0,
                     activation="gelu",batch_first=True,norm_first=True) for _ in range(layers))
        self.final=nn.LayerNorm(width)
    def forward(self,ids,numbers):
        mask=ids==0
        values=torch.stack((numbers,numbers.sign()*numbers.abs().log1p(),
                            numbers.sin(),numbers.cos()-1),dim=-1)
        latent=self.symbol(ids.long())+self.position[:ids.shape[1]]
        latent=latent+self.number(values)*(ids==VOCAB["NUMBER"]).unsqueeze(-1)
        for layer in self.layers:
            latent=layer(latent,src_key_padding_mask=mask)
        return self.final(latent),mask

class FormalPolicy(nn.Module):
    def __init__(self,width=160,layers=4):
        super().__init__()
        self.formal=FormalEncoder(width,layers)
        self.observe=nn.Sequential(nn.Linear(HISTORY*6,width),nn.LayerNorm(width),nn.GELU(),
                                   nn.Linear(width,width))
        self.cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.action=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,2))
        self.tasks=nn.Embedding(NTASK,width)
        self.query=nn.MultiheadAttention(width,4,batch_first=True)
        self.semantic=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,2))
    def by_encoding(self,history,encoded):
        state=self.observe(history)
        prog,mask=encoded
        selected,_=self.cross(state[:,None],prog,prog,key_padding_mask=mask,need_weights=False)
        return self.action(torch.cat((state,selected[:,0]),-1)).tanh()
    def forward(self,state,ids,numbers):
        return self.by_encoding(state,self.formal(ids,numbers))
    def answer(self,ids,numbers,task):
        hidden,mask=self.formal(ids,numbers)
        task=self.tasks(task.long())
        choice,_=self.query(task[:,None],hidden,hidden,key_padding_mask=mask,need_weights=False)
        return self.semantic(torch.cat((choice[:,0],hidden[:,0]),-1))

class NumericPolicy(nn.Module):
    def __init__(self,architecture,parameter_target):
        super().__init__()
        self.architecture=architecture
        inp=HISTORY*6+(0 if architecture=="A" else 32)
        width=max(64,round((parameter_target/2)**.5/16)*16)
        self.layers=nn.Sequential(nn.Linear(inp,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),
                                  nn.Linear(width,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,history,values):
        v=history if self.architecture=="A" else torch.cat((history,values),-1)
        return self.layers(v).tanh()

def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
