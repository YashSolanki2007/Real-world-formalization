"""Flat, AST-aware and recursively evaluated neural semantic learners."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v5.dsl import VOCAB
from .data import TASKS
from .language import CODE,MAX_NODES,MAX_TOKENS,OPS,STRUCTURE

SCALE=8.

class Numerical(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        if mode=="normalized":
            self.register_buffer("center",torch.zeros(()))
            self.register_buffer("spread",torch.full((),2.28))
        dim={"continuous":1,"sign":2,"normalized":2,"token":0,"hybrid":4}[mode]
        if mode in ("token","hybrid"):
            self.digit=nn.Embedding(12,12)
            dim+=96
        self.mlp=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,width))
    def forward(self,x):
        center=getattr(self,"center",0.)
        spread=getattr(self,"spread",2.28)
        normalized=(x-center)/spread
        choices={"continuous":(x,),
                 "sign":(x.sign(),x.abs().log1p()),
                 "normalized":(normalized,normalized.abs()),
                 "hybrid":(x/SCALE,x.sign(),x.abs().log1p(),x.square().log1p()),
                 "token":()}[self.mode]
        fields=list(q.unsqueeze(-1) for q in choices)
        if self.mode in ("hybrid","token"):
            factor=torch.tensor([10**n for n in range(7)],device=x.device)
            digits=(x.abs().mul(100000).round().long().unsqueeze(-1)//factor)%10
            digit=torch.cat((digits,(10+(x<0).long()).unsqueeze(-1)),dim=-1)
            fields.append(self.digit(digit).flatten(-2))
        return self.mlp(torch.cat(fields,dim=-1))

class Heads(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.event=nn.Linear(width,6+len(OPS))
        self.struct=nn.Linear(width,len(STRUCTURE))
        self.answer=nn.Linear(width,2)
    def forward(self,points,answer,summary):
        h=self.event(points)
        a=self.answer(answer)
        return {"number":h[...,0],"binary":h[...,1],"active":h[...,2],"order":h[...,3],
                "branch":h[...,4],"kind":h[...,5],"operation":h[...,6:],
                "answer_num":a[...,0],"answer_bool":a[...,1],
                "structure":self.struct(summary)}

def at(x,ids):
    return x.gather(1,ids.long().unsqueeze(-1).expand(-1,-1,x.shape[-1]))

class Transformer(nn.Module):
    def __init__(self,width,layers,arch,numerics,trace=False):
        super().__init__()
        self.arch=arch
        self.trace_trace=trace
        self.number=Numerical(width,numerics)
        self.position=nn.Parameter(torch.randn(MAX_TOKENS,width)*.02)
        self.embed=nn.Embedding(len(VOCAB) if arch=="flat" else len(OPS),width,padding_idx=0)
        self.task=nn.Embedding(len(TASKS),width)
        if arch=="ast":
            self.depth=nn.Embedding(46,width)
            self.scope=nn.Embedding(24,width)
            self.links=nn.Linear(3*width,width,bias=False)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(width,4,width*4,
                        dropout=0.,batch_first=True,norm_first=True,activation="gelu") for _ in range(layers))
        self.end=nn.LayerNorm(width)
        self.query=nn.Parameter(torch.randn(2+MAX_NODES,width)*.02)
        self.cross=nn.MultiheadAttention(width,4,dropout=0,batch_first=True)
        self.heads=Heads(width)
    def forward(self,b,events=True):
        task=self.task(b["task"].long())
        if self.arch=="flat":
            ids=b["ids"].long()
            mask=ids==0
            h=self.embed(ids)+self.position[:ids.shape[1]]
            h=h+self.number(b["numbers"])*(ids==VOCAB["NUMBER"]).unsqueeze(-1)
            h=h+task.unsqueeze(1)
        else:
            ids=b["ops"].long()
            mask=ids==0
            mask[:,0]=False
            actual=self.embed(ids)
            graph=b["child"].long()
            links=[at(actual,graph[:,:,col]) for col in range(3)]
            h=actual+self.position[:ids.shape[1]]+self.depth(b["depth"].long())+self.scope(b["scope"].long())
            h=h+self.number(b["literal"])*(ids==CODE["NUMBER"]).unsqueeze(-1)+self.links(torch.cat(links,dim=-1))
            h=h+task.unsqueeze(1)
        for layer in self.layers:
            h=layer(h,src_key_padding_mask=mask)
        h=self.end(h)
        if self.arch=="flat":
            # A constant slot bank is cropped only to the maximum public tensor length.
            q=2+(b["ops"].shape[1] if events else 0)
            queries=self.query[:q].unsqueeze(0)+task.unsqueeze(1)
            decoded,_=self.cross(queries,h,h,key_padding_mask=mask,need_weights=False)
            a=decoded[:,:2]
            points=decoded[:,2:]
            summary=h[:,0]
        else:
            a=at(h,b["roots"])+self.query[:2]
            decoded,_=self.cross(a,h,h,key_padding_mask=mask,need_weights=False)
            a=a+decoded
            points=h
            summary=h[:,0]
        return self.heads(points,a,summary)

class Recursive(nn.Module):
    def __init__(self,width,layers,numerics):
        super().__init__()
        self.embed=nn.Embedding(len(OPS),width,padding_idx=0)
        self.num=Numerical(width,numerics)
        self.scope=nn.Embedding(24,width)
        self.depth=nn.Embedding(46,width)
        self.input=nn.Linear(width*4,width*2)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(width*2),nn.Linear(width*2,width*2),
                                   nn.SiLU(),nn.Linear(width*2,width*2)) for _ in range(layers))
        self.output=nn.Linear(width*2,width)
        self.semantic=nn.Linear(width,2)
        self.heads=Heads(width)
        self.structures=nn.Embedding(len(TASKS),width)
    def forward(self,b,events=True):
        ids=b["ops"].long()
        batch,width=ids.shape
        literal=b["literal"].flatten()
        emb=(self.embed(ids)+self.scope(b["scope"].long())+self.depth(b["depth"].long()))
        emb=emb+self.num(b["literal"])*(ids==CODE["NUMBER"]).unsqueeze(-1)
        emb=emb.flatten(0,1)
        offset=(torch.arange(batch,device=ids.device)*width).view(batch,1,1)
        parent=(b["child"].long()+offset).view(batch*width,3)
        payload=emb.new_zeros((batch*width,emb.shape[-1]))
        number_mask=ids.flatten()==CODE["NUMBER"]
        for selected in b["schedule"]:
            inputs=parent.index_select(0,selected).flatten()
            features=payload.index_select(0,inputs).view(len(selected),-1)
            node=emb.index_select(0,selected)
            state=self.input(torch.cat((node,features),dim=-1))
            for update in self.blocks:
                state=state+update(state)
            hidden=self.output(state)
            scaled=self.semantic(hidden)
            # Only lexical literals enter the recursion as exact numeric inputs.
            value=torch.where(number_mask.index_select(0,selected),literal.index_select(0,selected)/SCALE,scaled[:,0])
            new=torch.cat((value.unsqueeze(1),scaled[:,1:2],hidden[:,2:]),dim=-1)
            payload=payload.index_copy(0,selected,new.to(payload.dtype))
        stack=payload.view(batch,width,-1)
        root=at(stack,b["roots"])
        valid=(ids!=0).float().unsqueeze(-1)
        pooled=(stack*valid).sum(1)/valid.sum(1).clamp_min(1)
        pooled=pooled+self.structures(b["task"].long())
        result=self.heads(stack,root,pooled)
        # Recursive answers and numeric trace readouts are the channels reused by parent cells.
        result.update(number=stack[...,0],binary=stack[...,1],
                      answer_num=root[...,0],answer_bool=root[...,1])
        return result

class RoutedInterpreter(nn.Module):
    """Learn operators on numerical/Boolean child states, with parser-provided binding routes."""
    def __init__(self,width,layers,numerics):
        super().__init__()
        self.embed=nn.Embedding(len(OPS),width,padding_idx=0)
        self.num=Numerical(width,numerics)
        self.core=nn.Linear(width+6,2*width)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(2*width),nn.Linear(2*width,2*width),
                                  nn.SiLU(),nn.Linear(2*width,2*width)) for _ in range(layers))
        self.hidden=nn.Linear(2*width,width)
        self.linear=nn.Embedding(len(OPS),12)
        self.value=nn.Linear(width,2)
        self.heads=Heads(width)
        self.task=nn.Embedding(len(TASKS),width)
        self.register_buffer("routes",torch.tensor([x in ("LET","REF","BIND","RETURN","ANSWER","FIX") for x in OPS]))
    def learned_operator(self,meta,child,op):
        h=self.core(torch.cat((meta,child),dim=1))
        for m in self.blocks:
            h=h+m(h)
        hidden=self.hidden(h)
        linear=self.linear(op).reshape(-1,2,6)
        return hidden,self.value(hidden)+torch.bmm(linear,child.unsqueeze(-1)).squeeze(-1)

    def supervised_operator_loss(self,b):
        ops=b["ops"].long()
        index=b["child"].long()
        value=b["values"].float()
        kind=b["kind"].bool()
        state=torch.stack((torch.where(kind,0.,value/SCALE),torch.where(kind,torch.where(value>0,8.,-8.),0.)),dim=-1)
        chunks=[at(state,index[...,j]) for j in range(3)]
        children=torch.cat(chunks,dim=-1)
        available=b["rank"]>=0
        needed=torch.stack([(at(available.unsqueeze(-1),index[...,j]).squeeze(-1))|(index[...,j]==0)
                            for j in range(3)]).all(0)
        active=available&needed&~self.routes[ops]&(ops!=CODE["NUMBER"])&(ops!=CODE["TRUE"])&(
            ops!=CODE["FALSE"])&(ops!=CODE["CALL"])
        use=active.flatten().nonzero().flatten()
        if not len(use):
            return value.new_zeros(())
        meta=self.embed(ops).flatten(0,1).index_select(0,use)
        child=children.flatten(0,1).index_select(0,use)
        ob=ops.flatten().index_select(0,use)
        _,predicted=self.learned_operator(meta,child,ob)
        real=value.flatten()[use]
        boolean=kind.flatten()[use]
        numerical=numeric_loss(predicted[:,0],real)
        binary=F.binary_cross_entropy_with_logits(predicted[:,1].float(),real.clamp(0,1),reduction="none")
        return torch.where(boolean,binary,numerical).mean()

    def forward(self,b,events=True,teacher_forced=False):
        ops=b["ops"].long()
        bsz,n=ops.shape
        op=ops.flatten()
        literal=b["literal"].flatten()
        inp=self.embed(ops)+self.num(b["literal"])*(ops==CODE["NUMBER"]).unsqueeze(-1)
        inp=inp.flatten(0,1)
        row_shift=torch.arange(bsz,device=ops.device).view(-1,1,1)*n
        edges=(b["child"].long()+row_shift).view(-1,3)
        estimates=inp.new_zeros((bsz*n,2))
        readouts=estimates if teacher_forced else None
        if teacher_forced:
            exact=b["values"].flatten()
            ordinal=b["rank"].flatten()
            boolean=b["kind"].flatten().bool()
        memory=inp.new_zeros((bsz*n,inp.shape[-1]))
        for use in b["schedule"]:
            child=estimates.index_select(0,edges.index_select(0,use).flatten()).reshape(len(use),6)
            meta=inp.index_select(0,use)
            the_ops=op.index_select(0,use)
            mh,predicted=self.learned_operator(meta,child,the_ops)
            number_mask=the_ops==CODE["NUMBER"]
            known_true=the_ops==CODE["TRUE"]
            known_false=the_ops==CODE["FALSE"]
            val=torch.where(number_mask,literal.index_select(0,use)/SCALE,predicted[:,0])
            val=torch.where(known_true,1.,torch.where(known_false,0.,val))
            logits=torch.where(known_true,8.,torch.where(known_false,-8.,predicted[:,1]))
            fresh=torch.stack((val,logits),dim=-1)
            # This is lexical routing only. No mathematical or logical operation uses this branch.
            fresh=torch.where(self.routes[the_ops].unsqueeze(1),child[:,:2],fresh)
            if teacher_forced:
                readouts=readouts.index_copy(0,use,fresh.to(estimates.dtype))
                valid_teacher=ordinal.index_select(0,use)>=0
                exact_next=exact.index_select(0,use)
                bool_next=boolean.index_select(0,use)
                exact_vector=torch.stack((exact_next/SCALE,torch.where(exact_next>0,8.,-8.)),dim=1)
                support=torch.stack((~bool_next,bool_next),dim=1)&valid_teacher[:,None]
                fresh=torch.where(support,exact_vector,fresh)
            estimates=estimates.index_copy(0,use,fresh.to(estimates.dtype))
            memory=memory.index_copy(0,use,mh.to(memory.dtype))
        guesses=(readouts if teacher_forced else estimates).view(bsz,n,2)
        words=memory.view(bsz,n,-1)
        valid=(ops!=0).float().unsqueeze(-1)
        pooled=(words*valid).sum(1)/valid.sum(1).clamp_min(1)+self.task(b["task"].long())
        root=at(guesses,b["roots"])
        ret=self.heads(words,at(words,b["roots"]),pooled)
        ret.update(number=guesses[...,0],binary=guesses[...,1],answer_num=root[...,0],answer_bool=root[...,1])
        return ret

def build(arch,width,layers,mode="hybrid"):
    if arch=="routed": return RoutedInterpreter(width,layers,mode)
    if arch=="recursive": return Recursive(width,layers,mode)
    return Transformer(width,layers,arch,mode)

def schedule(level,ops,device):
    tags=level.ravel()
    positive=ops.ravel()!=0
    chunks=[np.flatnonzero((tags==j)&positive) for j in range(int(tags.max())+1)]
    return [torch.from_numpy(x).to(device) for x in chunks if len(x)]

def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def masked_average(x,mask,dim):
    x=x.float()
    return ((x*mask).sum(dim)/mask.sum(dim).clamp_min(1)).mean()

def numeric_loss(pred,expected):
    return F.smooth_l1_loss(pred.float(),expected/SCALE,reduction="none",beta=.045)

def aligned(b,model_name,out):
    if model_name=="flat":
        # Chronological labels are supervision, never fed to the flat network.
        ordinal=b["rank"].long()
        viewed=torch.argsort(torch.where(ordinal>=0,ordinal,torch.full_like(ordinal,300)),dim=1)
        columns=("rank","values","ops","kind","branch")
        return {k:b[k].gather(1,viewed) for k in columns}
    return {k:b[k] for k in ("rank","values","ops","kind","branch")}

def loss(model_name,out,b,trace_on,structure_on):
    actual=b["roots"]!=0
    kind=b["answer_kind"].bool()
    errnum=numeric_loss(out["answer_num"],b["answers"])
    errbool=F.binary_cross_entropy_with_logits(out["answer_bool"].float(),b["answers"].clamp(0,1),reduction="none")
    answer=masked_average(torch.where(kind,errbool,errnum),actual,1)
    if not trace_on and not structure_on: return answer,answer,answer.new_zeros(()),answer.new_zeros(())
    if trace_on:
        labels=aligned(b,model_name,out)
        valid=labels["rank"]>=0
        kn=labels["kind"].bool()
        ae=F.binary_cross_entropy_with_logits(out["binary"].float(),labels["values"].clamp(0,1),reduction="none")
        an=numeric_loss(out["number"],labels["values"])
        error=masked_average(torch.where(kn,ae,an),valid&(labels["ops"]!=CODE["CALL"]),1)
        ce=F.cross_entropy(out["operation"].float().transpose(1,2),labels["ops"].long(),reduction="none")
        op=masked_average(ce,valid,1)
        active=F.binary_cross_entropy_with_logits(out["active"].float(),valid.float(),reduction="mean")
        branch=F.binary_cross_entropy_with_logits(out["branch"].float(),labels["branch"].clamp_min(0).float(),reduction="none")
        rank=F.smooth_l1_loss(out["order"].float(),labels["rank"].clamp_min(0)/16.,reduction="none")
        order=masked_average(rank,valid,1)
        middle=error+.12*op+.08*active+.07*masked_average(branch,labels["branch"]>=0,1)+.06*order
    else: middle=answer.new_zeros(())
    structural=(F.binary_cross_entropy_with_logits(out["structure"].float(),b["structure"].float())
                if structure_on else answer.new_zeros(()))
    return answer+1.2*middle+.25*structural,answer,middle,structural
