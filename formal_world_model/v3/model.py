"""Matched recurrent convolutional action policies and condition encoders."""
import torch
from torch import nn
from torch.nn import functional as F

from .language import TOKENS

SIZES={100:(16,64),500:(40,144),1000:(64,192),5000:(144,440)}
METHODS=("structured","token","film","cross")


class Executor(nn.Module):
    def __init__(self,variant,size=500,method="structured"):
        super().__init__()
        if variant not in "ABCDNHLSGO":
            raise ValueError(variant)
        ch,width=SIZES[size]
        self.variant,self.size,self.method=variant,size,method
        self.op=nn.Embedding(6,12,padding_idx=0)
        self.coord=nn.Embedding(65,10)
        self.identity=nn.Embedding(15,6,padding_idx=0)
        self.tiles=nn.ModuleList([nn.Embedding(k,4) for k in (4,4,7,3,15)])
        self.hist=nn.ModuleList([nn.Embedding(k,6,padding_idx=0) for k in (8,5,52)])
        self.recurrent=nn.GRU(18,24,batch_first=True)
        self.conv=nn.Sequential(nn.Conv2d(27,ch,3,padding=1),nn.GELU(),
                                nn.Conv2d(ch,ch,3,padding=1),nn.GELU(),
                                nn.Conv2d(ch,ch,3,padding=1),nn.GELU())
        self.board=nn.Sequential(nn.Linear(ch*64,width),nn.LayerNorm(width),nn.GELU())
        self.goal=nn.Sequential(nn.Linear(31,48),nn.GELU())
        if variant=="B":
            self.tokens=nn.Embedding(len(TOKENS),24,padding_idx=0)
            self.program=nn.Sequential(nn.Linear(72,48),nn.GELU())
        if variant=="C":
            self.nodes=nn.ModuleList([nn.Embedding(k,8,padding_idx=0) for k in (9,3,22,4)])
            self.program=nn.Sequential(nn.Linear(96,48),nn.GELU())
        self.condition=nn.Sequential(nn.Linear(54,48),nn.GELU())
        if method=="token" and variant in "DNL":
            self.condition_token=nn.Embedding(270,12,padding_idx=0)
            self.token_project=nn.Sequential(nn.Linear(96,48),nn.GELU())
        if method=="film" and variant in "DNL":
            self.modulation=nn.Linear(48,2*width)
        if method=="cross" and variant in "DNL":
            self.query=nn.Linear(width,48)
            self.attention=nn.MultiheadAttention(48,4,batch_first=True)
            self.condition_parts=nn.Linear(12,48)
        self.shared=nn.Sequential(nn.Linear(width+ch+24+9+48,width),nn.LayerNorm(width),nn.GELU(),
                                  nn.Linear(width,width),nn.GELU())
        self.policy=nn.Linear(width,7)
        if variant=="H":
            self.hier=nn.Sequential(nn.Linear(2*ch+24+9+48,width),nn.GELU())
            self.hier_op=nn.Linear(width,5)
            self.hier_target=nn.Linear(width,65)
            self.hier_embed=nn.Linear(17,48)
        self.register_buffer("locations",torch.arange(64),persistent=False)

    def positional_pool(self,x,mask):
        axis=torch.linspace(-1,1,x.shape[1],device=x.device)[None,:,None]
        count=mask.sum(dim=1).clamp_min(1)
        return torch.cat(tuple((x*mask*w).sum(dim=1)/count for w in (1,axis,axis.square())),dim=-1)

    def formal(self,cond):
        op,target,color,bin_pos,remaining,identity,pc,flags=cond.long().unbind(-1)
        numbers=torch.stack((color/3,remaining/8,pc/128,flags/127,
                             target.div(8,rounding_mode="floor")/8,target.remainder(8)/8,
                             bin_pos.div(8,rounding_mode="floor")/8,bin_pos.remainder(8)/8),dim=-1)
        rules=((flags[:,None]>>torch.arange(7,device=flags.device))&1).to(numbers.dtype)
        raw=torch.cat((self.op(op),self.coord(target),self.coord(bin_pos),self.identity(identity),
                       numbers,rules,numbers[:,:1]),dim=-1)
        if self.variant in "DNL" and self.method=="token":
            ids=cond.long()+torch.tensor((1,7,72,76,141,150,164,1),device=cond.device)
            return self.token_project(self.condition_token(ids.clamp_max(269)).flatten(1))
        return self.condition(raw)

    def forward(self,batch,level=3,return_aux=False):
        grid=batch["grid"].long()
        state=batch["state"].long()
        cond=batch["condition"].long()
        goals=batch["goals"].float()
        if self.variant in "GO":
            requested=goals[:,7:].reshape(len(goals),8,3).long()
            ordering=(requested[:,:,0]*3+requested[:,:,1]).argsort(dim=1,stable=True)
            canonical=requested.gather(1,ordering[:,:,None].expand(-1,-1,3))
            canonical=canonical.clone()
            canonical[:,:,2]=0
            flags=goals[:,:7] if self.variant=="G" else torch.zeros_like(goals[:,:7])
            goals=torch.cat((flags,canonical.reshape(len(goals),24).float()),dim=-1)
        agent=state[:,0]
        positions=self.locations[None,:]
        actual=agent[:,None]
        marker=(actual==positions).float()
        relative_row=(positions//8-actual//8)/8
        relative_col=(positions%8-actual%8)/8
        terrain=[e(grid[:,i]) for i,e in enumerate(self.tiles)]
        spatial_cond=cond if self.variant in "DNL" and level>=3 else torch.zeros_like(cond)
        target,bin_pos=spatial_cond[:,1:2],spatial_cond[:,3:4]
        active=(spatial_cond[:,0:1]>0)
        target_map=(positions==target)&active
        bin_map=(positions==bin_pos)&active
        if self.variant=="S":
            # Mark all observable objects and bins compatible with any outstanding goal.
            # The network still selects the active request, object, phase, and action.
            requests=goals[:,7:].long().reshape(len(grid),8,3)
            color=F.one_hot(requests[:,:,0],4)[:,:,1:]
            place=F.one_hot(requests[:,:,1],3)[:,:,1:]
            remaining=((place[:,:,:,None]*color[:,:,None,:]).sum(1)-state[:,2:8].reshape(len(grid),2,3))>0
            item=(grid[:,2]-1).remainder(3)
            target_map=(grid[:,2]>0)&remaining.any(1).gather(1,item)
            bin_map=(grid[:,3]>0)&remaining.any(2).gather(1,(grid[:,3]-1).clamp_min(0))
        nearby=((positions//8-target//8).abs()+(positions%8-target%8).abs()).float()/14
        if level<4: nearby=torch.zeros_like(nearby)
        features=torch.cat((*terrain,torch.stack((marker,relative_row,relative_col,target_map,bin_map,
                                                 nearby*active,(grid[:,0]==2).float()),dim=-1)),dim=-1)
        maps=self.conv(features.reshape(len(grid),8,8,-1).permute(0,3,1,2))
        local=maps.flatten(2).gather(2,agent[:,None,None].expand(-1,maps.shape[1],1)).squeeze(-1)
        board=self.board(maps.flatten(1))
        history=batch["history"].long()
        _,memory=self.recurrent(torch.cat([embed(history[:,:,i]) for i,embed in enumerate(self.hist)],dim=-1))
        carry=state[:,1:2].ne(0).float()
        attrs=torch.cat((carry,state[:,2:8].float()/4,state[:,8:9].float()/255,state[:,1:2].float()/14),dim=-1)
        base=self.goal(goals)
        aux=None
        if self.variant=="B":
            tokens=batch["words"].long()
            prompt=base+self.program(self.positional_pool(self.tokens(tokens),(tokens!=0).unsqueeze(-1)))
        elif self.variant=="C":
            nodes=batch["ast"].long()
            em=torch.cat([embed(nodes[:,:,i]) for i,embed in enumerate(self.nodes)],dim=-1)
            prompt=base+self.program(self.positional_pool(em,(nodes[:,:,0]!=0).unsqueeze(-1)))
        elif self.variant in "DNL":
            prompt=base+self.formal(spatial_cond)
            if self.method=="film" and self.variant in "DNL":
                gamma,beta=self.modulation(prompt).chunk(2,-1)
                board=board*(1+gamma.tanh())+beta
            elif self.method=="cross" and self.variant in "DNL":
                parts=self.condition_parts(prompt.reshape(len(prompt),4,12))
                update,_=self.attention(self.query(board)[:,None],parts,parts,need_weights=False)
                prompt=prompt+update[:,0]
        elif self.variant=="H":
            h=self.hier(torch.cat((local,maps.mean((2,3)),memory[0],attrs,base),dim=-1))
            op_distribution=self.hier_op(h)
            target_distribution=self.hier_target(h)
            aux=(op_distribution,target_distribution)
            chosen_op=op_distribution.float().softmax(-1)
            chosen_target=target_distribution.float().softmax(-1)
            coords=chosen_target@self.coord.weight.float()
            prompt=base+self.hier_embed(torch.cat((chosen_op,coords,chosen_target[:,64:65],
                                                  chosen_target.max(dim=-1,keepdim=True).values),dim=-1))
        else:
            prompt=base
        hidden=self.shared(torch.cat((board,local,memory[0],attrs,prompt),dim=-1))
        logits=self.policy(hidden)
        return (logits,aux) if return_aux else logits


def trainable(model):
    return sum(x.numel() for x in model.parameters() if x.requires_grad)


def select(logits,uniform=None):
    p=logits.float().softmax(dim=-1)
    if uniform is None:
        return logits.argmax(dim=-1),p
    return (uniform[:,None]>p.cumsum(-1)).sum(dim=-1).clamp_max(logits.shape[-1]-1),p


def flop_estimate(model,batch):
    total=0
    hooks=[]
    def count(module,inputs,output):
        nonlocal total
        if isinstance(module,nn.Linear): total+=2*output.numel()*module.in_features
        if isinstance(module,nn.Conv2d): total+=2*output.numel()*module.in_channels*module.kernel_size[0]*module.kernel_size[1]
        if isinstance(module,nn.GRU): total+=2*sum(p.numel() for n,p in module.named_parameters() if "weight" in n)*inputs[0].shape[0]*inputs[0].shape[1]
        if isinstance(module,nn.MultiheadAttention):
            q,k,v=inputs
            total+=2*module.embed_dim**2*(q.shape[1]*2+k.shape[1]+v.shape[1])*q.shape[0]
            total+=4*module.embed_dim*q.shape[1]*k.shape[1]*q.shape[0]
    for mod in model.modules():
        if isinstance(mod,(nn.Linear,nn.Conv2d,nn.GRU,nn.MultiheadAttention)):
            hooks.append(mod.register_forward_hook(count))
    try:
        with torch.no_grad(): model(batch)
    finally:
        for hook in hooks: hook.remove()
    return total//len(batch["grid"])
