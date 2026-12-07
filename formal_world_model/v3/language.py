"""Typed delivery programs and observation-only execution."""
from dataclasses import asdict, dataclass, field
import re

from ..v2_protocol import SCOPE

COLORS=("RED","GREEN","BLUE")
BINS=("BIN_A","BIN_B")
RULES=("NO_COLLISION","NO_RESTRICTED","NO_DAMAGE","NO_FRAGILE","NO_RED","NO_GREEN","NO_BLUE")
OPS=("APPROACH","ACQUIRE","TRANSPORT","RELEASE","WAIT")
SELECTORS=("FIRST","LAST","NEAR")
MAX_DELIVERIES=8
MAX_STEPS=128
TOKENS=("<pad>","(",")","PROGRAM","SEQ","LET","SELECT","ALWAYS","UNTIL","COLLECTED","REPEAT","IF",
        "CARRYING","RETRY","TRUE","x","y",*OPS,*COLORS,*BINS,*RULES,*SELECTORS,*(str(i) for i in range(1,9)))
WORD_ID={word:i for i,word in enumerate(TOKENS)}
MAX_TOKENS=256


@dataclass(frozen=True)
class Goal:
    color: str
    bin: str
    count: int


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple


@dataclass(frozen=True)
class Program:
    rules: tuple
    goals: tuple
    body: Node
    code: tuple
    tasks: tuple
    source: str


@dataclass(frozen=True, slots=True)
class Visible:
    terrain: tuple
    surface: tuple
    objects: tuple
    items: tuple  # Observable (stable marker identity, tile, color index, fragility).
    agent: int
    held: int
    bins: tuple
    counts: tuple
    flags: int
    picked: tuple = ()


@dataclass(frozen=True, slots=True)
class Condition:
    op: int
    target: int=64
    color: int=3
    destination: int=64
    remaining: int=0
    identity: int=0
    pc: int=0
    rule_bits: int=0
    repairs: int=0


def syntax(source):
    words=re.findall(r"[A-Za-z0-9_]+|[()]",source)
    if "".join(words)!=re.sub(r"\s+","",source) or len(words)>MAX_TOKENS:
        raise ValueError("Invalid symbols or program too long")
    stack=[[]]
    for word in words:
        if word=="(":
            if len(stack)>24: raise ValueError("Program nesting is too deep")
            stack.append([])
        elif word==")":
            if len(stack)==1: raise ValueError("Unexpected closing parenthesis")
            node=tuple(stack.pop())
            stack[-1].append(node)
        else:
            stack[-1].append(word)
    if len(stack)!=1 or len(stack[0])!=1 or not isinstance(stack[0][0],tuple):
        raise ValueError("Expected one complete program")
    return stack[0][0]


def lex(source):
    return [WORD_ID[w] for w in re.findall(r"[A-Za-z0-9_]+|[()]",source)]


def number(x):
    if not isinstance(x,str) or x not in tuple(str(i) for i in range(1,9)):
        raise ValueError("Expected integer from 1 through 8")
    return int(x)


def compile_program(source):
    root=syntax(source)
    if len(root)!=4 or root[0]!="PROGRAM":
        raise ValueError("Expected PROGRAM with ALWAYS, UNTIL and a body")
    inv,term,tree=root[1:]
    if not isinstance(inv,tuple) or not inv or inv[0]!="ALWAYS" or any(r not in RULES for r in inv[1:]):
        raise ValueError("Invalid ALWAYS clause")
    rules=tuple(inv[1:])
    if len(set(rules))!=len(rules):
        raise ValueError("Duplicate invariant")
    if not isinstance(term,tuple) or len(term)<2 or term[0]!="UNTIL":
        raise ValueError("Missing termination condition")
    goals=[]
    for g in term[1:]:
        if not isinstance(g,tuple) or len(g)!=4 or g[0]!="COLLECTED" or g[1] not in COLORS or g[2] not in BINS:
            raise ValueError("Invalid COLLECTED predicate")
        if "NO_"+g[1] in rules:
            raise ValueError("Target contradicts the prohibition")
        goals.append(Goal(g[1],g[2],number(g[3])))
    if len({(g.color,g.bin) for g in goals})!=len(goals):
        raise ValueError("Duplicate goal")
    code=[]
    def variable(name,env):
        if not isinstance(name,str) or name not in env:
            raise ValueError(f"Undefined object variable {name}")
        return env[name]
    def block(node,env):
        if not isinstance(node,tuple) or not node or not isinstance(node[0],str):
            raise ValueError("Expected operation expression")
        op,*args=node
        if op=="SEQ" and args:
            return Node(op,tuple(block(child,env) for child in args))
        if op=="LET" and len(args)==2 and args[0] in ("x","y"):
            name,selector=args
            if (not isinstance(selector,tuple) or len(selector)!=3 or selector[0]!="SELECT"
                    or selector[1] not in COLORS or selector[2] not in SELECTORS):
                raise ValueError("SELECT requires a color and observable selection rule")
            if "NO_"+selector[1] in rules:
                raise ValueError("SELECT contradicts an invariant")
            env[name]=selector[1:]
            code.append(("LET",name,*selector[1:]))
            return Node(op,(name,*selector[1:]))
        if op=="REPEAT" and len(args)==2:
            n=number(args[0])
            before=len(code)
            parsed=block(args[1],env.copy())
            leaf=code[before:]
            if len(code)+len(leaf)*(n-1)>MAX_STEPS:
                raise ValueError("Expanded instruction budget exceeded")
            # Compile each copy so jump offsets remain valid.
            for _ in range(n-1): block(args[1],env.copy())
            return Node(op,(n,parsed))
        if op=="IF" and len(args)==3:
            test,yes,no=args
            if not isinstance(test,tuple) or len(test)!=2 or test[0]!="CARRYING":
                raise ValueError("IF expects a CARRYING predicate")
            variable(test[1],env)
            entry=len(code)
            code.append(None)
            yn=block(yes,env.copy())
            skip=len(code)
            code.append(None)
            code[entry]=("IF",test[1],len(code))
            nn=block(no,env.copy())
            code[skip]=("JUMP",len(code))
            return Node(op,(test[1],yn,nn))
        if op=="RETRY" and len(args)==2:
            act,pred=args
            if (not isinstance(act,tuple) or not isinstance(pred,tuple) or len(act)!=2
                    or len(pred)!=2 or act[0]!="ACQUIRE" or pred!=("CARRYING",act[1])):
                raise ValueError("RETRY requires ACQUIRE(x) UNTIL CARRYING(x)")
            variable(act[1],env)
            code.append(("ACQUIRE",act[1]))
            return Node(op,(act[1],))
        if op in OPS[:4] and len(args)==(1 if op in OPS[:2] else 2):
            variable(args[0],env)
            if len(args)==2 and args[1] not in BINS:
                raise ValueError("Expected destination type BIN")
            code.append((op,*args))
            return Node(op,tuple(args))
        if op=="WAIT" and args==["TRUE"]:
            code.append(("WAIT",))
            return Node(op,("TRUE",))
        raise ValueError(f"Unknown or malformed operation {op}")
    body=block(tree,{})
    if len(code)>MAX_STEPS: raise ValueError("Program exceeds instruction budget")
    # Abstract execution tracks binding colors, carrying, source contact, and destination contact.
    def abstract(pc=0, env=None, carried=None, near=None, at_bin=None, deliveries=()):
        env={} if env is None else env
        while pc<len(code):
            op,*args=code[pc]
            if op=="LET":
                if carried is not None:
                    raise ValueError("Cannot rebind while carrying")
                env[args[0]]=args[1:]
                near,at_bin=None,None
            elif op=="IF":
                if carried!=args[0]:
                    pc=args[1]
                    continue
            elif op=="JUMP":
                pc=args[0]
                continue
            elif op=="APPROACH":
                if carried is not None:
                    raise ValueError("APPROACH requires empty hands")
                near=args[0]
            elif op=="ACQUIRE":
                if near!=args[0] or carried is not None:
                    raise ValueError("ACQUIRE must follow APPROACH")
                carried=args[0]
            elif op=="TRANSPORT":
                if carried!=args[0]:
                    raise ValueError("TRANSPORT requires the bound object")
                at_bin=args[1]
            elif op=="RELEASE":
                if carried!=args[0] or at_bin!=args[1]:
                    raise ValueError("RELEASE requires TRANSPORT to its destination")
                deliveries=(*deliveries,(*env[args[0]],args[1]))
                carried,near,at_bin=None,None,None
            pc+=1
        return deliveries
    tasks=abstract()
    if len(tasks)>MAX_DELIVERIES or not tasks:
        raise ValueError("Invalid delivery count")
    implied={(c,d):sum(a==c and b==d for a,_,b in tasks) for c,_,d in tasks}
    if implied!={(g.color,g.bin):g.count for g in goals}:
        raise ValueError("Program cannot satisfy termination counts abstractly")
    return Program(rules,tuple(goals),body,tuple(code),tasks,source)


def delivery(color,destination,selection="FIRST",style="plain",variable="x"):
    v=variable
    bind=f"(LET {v} (SELECT {color} {selection}))"
    before=f"(APPROACH {v}) (RETRY (ACQUIRE {v}) (CARRYING {v}))"
    after=f"(TRANSPORT {v} {destination}) (RELEASE {v} {destination})"
    if style=="branch":
        operations=f"(IF (CARRYING {v}) (SEQ {after}) (SEQ {before} {after}))"
    elif style=="nested":
        operations=f"(SEQ (SEQ {before}) (SEQ {after}))"
    else:
        operations=f"{before} {after}"
    return f"(SEQ {bind} {operations})"


def source_for(groups,rules,style="plain",variable="x"):
    totals={}
    chunks=[]
    for c,b,n,s in groups:
        totals[c,b]=totals.get((c,b),0)+n
        unit=delivery(c,b,s,style,variable)
        chunks.append(f"(REPEAT {n} {unit})" if n>1 else unit)
    return "(PROGRAM (ALWAYS "+" ".join(rules)+") (UNTIL "+" ".join(
        f"(COLLECTED {c} {b} {n})" for (c,b),n in totals.items())+") (SEQ "+" ".join(chunks)+"))"


def choose(obs,color,selection,fragile):
    c=COLORS.index(color)
    eligible=[item for item in obs.items if item[1]>=0 and item[2]==c
              and (not fragile or not item[3])]
    if not eligible:
        return None
    if selection=="LAST":
        return max(eligible)
    if selection=="NEAR":
        r,s=divmod(obs.agent,8)
        return min(eligible,key=lambda item:(abs(item[1]//8-r)+abs(item[1]%8-s),item[0]))
    return min(eligible)


def done(obs,p):
    return all(obs.counts[BINS.index(g.bin)*3+COLORS.index(g.color)]>=g.count for g in p.goals)


@dataclass
class Machine:
    program: Program
    pc: int=0
    bindings: dict=field(default_factory=dict)
    remaining: int=0
    completed_ops: int=0
    repairs: int=0
    active_ticks: int=0
    failed: bool=False
    finished: bool=False
    released_before: int=0

    def __post_init__(self):
        self.remaining=len(self.program.tasks)

    def _get(self, obs):
        code=self.program.code
        self.active_ticks+=1
        if self.active_ticks>160:
            self.failed=True
        while self.pc<len(code) and not self.failed:
            op,*args=code[self.pc]
            if op=="LET":
                item=choose(obs,*args[1:], "NO_FRAGILE" in self.program.rules)
                if item is None:
                    self.failed=True
                    break
                self.bindings[args[0]]=item[0]
            elif op=="IF":
                if obs.held!=self.bindings[args[0]]:
                    self.pc=args[1]
                    continue
            elif op=="JUMP":
                self.pc=args[0]
                continue
            elif op!="WAIT":
                ident=self.bindings[args[0]]
                item=next(x for x in obs.items if x[0]==ident)
                _,position,color,_=item
                bin_idx=BINS.index(args[-1]) if op in ("TRANSPORT","RELEASE") else None
                destination=obs.bins[bin_idx] if bin_idx is not None else 64
                rule_bits=sum(1<<RULES.index(rule) for rule in self.program.rules)
                initial_pc=self.pc
                selected=op
                if obs.held not in (0,ident):
                    self.repairs+=1
                    return Condition(4,obs.agent,3,obs.agent,self.remaining,obs.held,initial_pc,rule_bits,self.repairs)
                if op in ("APPROACH","ACQUIRE"):
                    complete=obs.held==ident or op=="APPROACH" and obs.agent==position
                elif op=="TRANSPORT":
                    complete=obs.held==ident and obs.agent==destination
                else:
                    complete=position==-2-bin_idx
                if not complete:
                    if op=="ACQUIRE" and position>=0 and obs.agent!=position:
                        selected="APPROACH"
                        self.repairs+=1
                    elif op in ("TRANSPORT","RELEASE") and obs.held!=ident:
                        if position<0:
                            self.failed=True
                            break
                        selected="ACQUIRE" if obs.agent==position else "APPROACH"
                        self.repairs+=1
                    elif op=="RELEASE" and obs.agent!=destination:
                        selected="TRANSPORT"
                        self.repairs+=1
                    target=position if selected in OPS[:2] else destination
                    return Condition(1+OPS.index(selected),target if target>=0 else 64,color,destination,
                                     self.remaining,ident,initial_pc,rule_bits,self.repairs)
                self.completed_ops+=1
                if op=="RELEASE":
                    self.remaining-=1
            self.pc+=1
        self.finished=self.pc==len(code) and done(obs,self.program) and not self.failed
        return Condition(0,remaining=self.remaining,pc=self.pc,repairs=self.repairs)

    def condition(self,obs):
        token=SCOPE.set("formal")
        try:
            if type(obs) is not Visible:
                raise TypeError("Interpreter requires a plain observed-state record")
            return self._get(obs)
        finally:
            SCOPE.reset(token)


def abstract_feasible(program,obs):
    requirements={}
    for c,_,_ in program.tasks: requirements[c]=requirements.get(c,0)+1
    return all(sum(item[2]==COLORS.index(c) and item[1]>=0 and
                   (not item[3] or "NO_FRAGILE" not in program.rules) for item in obs.items)>=n
               for c,n in requirements.items())


def goal_features(program,level=0):
    tasks=list(program.tasks)
    rows=[[COLORS.index(c)+1,BINS.index(b)+1,SELECTORS.index(s)+1] for c,s,b in tasks]
    rows.extend([[0,0,0]]*(MAX_DELIVERIES-len(rows)))
    return ([int(rule in program.rules) for rule in RULES],rows,level)
