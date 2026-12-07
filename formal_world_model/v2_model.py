"""History-aware learned physics and strategy-conditioned policy."""
import re
import zlib

import numpy as np
import torch
from torch import nn

from .v2_protocol import OUTCOMES, active_colors, requirements

SIZE = 8
HISTORY = 32
WORD_LIMIT = 48
VOCAB = 1537


def task_features(observation, program):
    quantities = requirements(observation, program)
    active = active_colors(quantities, observation.deposited, program)
    avoid = {c.value for c in program.base.avoid}
    order = [c.value for c in program.base.order]
    names = ("RED", "GREEN", "BLUE")
    return [quantities.get(c, 0)/5 for c in range(3)] + [float(c in active) for c in range(3)] + [
        float(c in avoid) for c in names] + [float(order.index(c)+1)/3 if c in order else 0.0 for c in names] + [
        float(program.base.restricted), float(program.base.collision_free), float(program.no_damage),
        float(program.avoid_fragile), float(program.process)]


def instruction(program, kind):
    if kind == "A":
        return np.zeros(WORD_LIMIT,dtype=np.int16)
    text = program.natural() if kind == "B" else program.emit().lower()
    words = re.findall(r"[a-z_]+|\d+|[.;]", text.lower())[:WORD_LIMIT]
    ids = np.zeros(WORD_LIMIT,dtype=np.int16)
    ids[:len(words)] = [1+zlib.crc32(word.encode())%(VOCAB-1) for word in words]
    return ids


def observation_row(observation, history):
    h = np.zeros((HISTORY,3),dtype=np.uint8)
    if history:
        h[-min(len(history),HISTORY):] = history[-HISTORY:]
    return {
        "surface": np.array(observation.surface,dtype=np.uint8),
        "terrain": np.array(observation.terrain,dtype=np.uint8),
        "objects": np.array(observation.objects,dtype=np.int8)+1,
        "agent": np.uint8(observation.agent),
        "attributes": np.asarray((observation.carrying,*observation.deposited,*observation.initial_count),
                                 dtype=np.float32)/5,
        "history": h,
    }


class PhysicsModel(nn.Module):
    def __init__(self, width=144, channels=32, history=64):
        super().__init__()
        self.surface = nn.Embedding(5,8)
        self.terrain = nn.Embedding(5,8)
        self.objects = nn.Embedding(8,12)
        self.actions = nn.Embedding(8,12,padding_idx=0)
        self.past_surface = nn.Embedding(6,8,padding_idx=0)
        self.outcomes = nn.Embedding(OUTCOMES+1,16,padding_idx=0)
        self.memory = nn.GRU(36,history,batch_first=True)
        self.spatial = nn.Sequential(
            nn.Conv2d(31,channels,3,padding=1),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=1),nn.GELU(),
            nn.Conv2d(channels,channels,3,padding=1),nn.GELU(),
        )
        self.board = nn.Sequential(nn.Linear(channels*SIZE*SIZE,width),nn.LayerNorm(width),nn.GELU())
        self.summary = nn.Sequential(nn.Linear(width+history+channels+7,width),nn.LayerNorm(width),nn.GELU())
        self.primitive = nn.Embedding(7,width)
        self.event = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,OUTCOMES))
        self.register_buffer("positions",torch.arange(SIZE*SIZE),persistent=False)

    def encode(self, batch, length=HISTORY, shuffle=False):
        grid = torch.cat((self.surface(batch["surface"].long()),self.terrain(batch["terrain"].long()),
                          self.objects(batch["objects"].long())),dim=-1)
        agent = batch["agent"].long()
        distance_row = (self.positions//SIZE-agent[:,None]//SIZE)/SIZE
        distance_col = (self.positions%SIZE-agent[:,None]%SIZE)/SIZE
        position = torch.stack((distance_row,distance_col,self.positions == agent[:,None]),dim=-1)
        tile = torch.cat((grid,position),dim=-1).reshape(len(agent),SIZE,SIZE,-1).permute(0,3,1,2)
        spatial = self.spatial(tile)
        local = spatial.flatten(2).gather(2,agent[:,None,None].expand(-1,spatial.shape[1],1)).squeeze(-1)
        board = self.board(spatial.flatten(1))
        history = batch["history"].long()
        if shuffle:
            history = history.roll(13,dims=0)
        if length == 0:
            memory = torch.zeros((len(agent),self.memory.hidden_size),device=agent.device,dtype=board.dtype)
        else:
            a,s,e = history[:,-length:].unbind(dim=-1)
            x = torch.cat((self.actions(a),self.past_surface(s),self.outcomes(e)),dim=-1)
            _, memory = self.memory(x)
            memory = memory[0]
        return self.summary(torch.cat((board,local,memory,batch["attributes"]),dim=-1))

    def dynamics(self, latent, action=None):
        if action is None:
            return self.event(latent[:,None]+self.primitive.weight[None])
        return self.event(latent+self.primitive(action.long()))


class Policy(nn.Module):
    def __init__(self, width=144):
        super().__init__()
        self.structured = nn.Sequential(nn.Linear(17,48),nn.GELU())
        self.words = nn.Embedding(VOCAB,32,padding_idx=0)
        self.prompt = nn.Sequential(nn.Linear(64,48),nn.GELU())
        self.logits = nn.Sequential(nn.Linear(width+48,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,7))

    def forward(self, latent, goals, instruction_ids, kind):
        if kind == "A":
            prompt = self.structured(goals)
        else:
            ids = instruction_ids.long()
            embed = self.words(ids)
            present = (ids > 0).unsqueeze(-1)
            pos = torch.linspace(0,1,ids.shape[1],device=ids.device)[None,:,None]
            count = present.sum(dim=1).clamp_min(1)
            summary = torch.cat(((embed*present).sum(1)/count,(embed*present*pos).sum(1)/count),dim=-1)
            prompt = self.prompt(summary)
        return self.logits(torch.cat((latent,prompt),dim=-1))


def expected(predictions, numeric_scores):
    return (predictions.float().softmax(-1)*numeric_scores[:,None]).sum(-1)


def reverse_kl(logits, reference):
    p = logits.float().softmax(-1)
    logp = logits.float().log_softmax(-1)
    q = reference.detach()
    return (p*(logp-q.clamp_min(1.0e-12).log())).sum(-1).mean()


def abstract_kl(logits, prediction, reference, groups):
    dynamics = prediction.detach().float().softmax(-1)
    p = (logits.float().softmax(-1)[:,:,None]*dynamics).sum(dim=1)
    q = (reference.detach()[:,:,None]*dynamics).sum(dim=1)
    pa = torch.zeros_like(p).scatter_add(1,groups,p)
    qa = torch.zeros_like(q).scatter_add(1,groups,q)
    return (pa*(pa.clamp_min(1.0e-12).log()-qa.clamp_min(1.0e-12).log())).sum(-1).mean()
