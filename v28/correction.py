"""A bounded command language with type-constrained lexical generation."""

from functools import lru_cache
import re

import numpy as np

from v25.physics import PhysicsError,Program,unit

NUMBER=r"(?:[0-9]{1,2}(?:\.[0-9]{1,3})?|\.[0-9]{1,3})"
TOKEN=r"[A-Za-z][A-Za-z0-9_]*"


def products(symbols,unit_name):
    expected=unit(unit_name)
    sizes={key:unit(value) for key,value in symbols.items()}
    return [f"{k}*{j}" for k in sizes for j in sizes if k<=j and
            all(a+b==c for a,b,c in zip(sizes[k],sizes[j],expected)) and any(sizes[k]) and any(sizes[j])]


def type_terms(symbols,unit_name):
    expected=unit(unit_name)
    return sorted([k for k,v in symbols.items() if unit(v)==expected]+products(symbols,unit_name))


@lru_cache(maxsize=100)
def build_pattern(symbol_pairs,unit_name,dims):
    symbols=dict(symbol_pairs)
    terms=type_terms(symbols,unit_name)
    # Each summand has an actuator unit. The grammar permits composition, not a menu of corrections.
    leaves="(?:"+"|".join(re.escape(k).replace(r"\*",r" ?\* ?") for k in terms)+")"
    term=rf"(?:{NUMBER} ?\* ?)?{leaves}"
    expression=rf"-?{term}(?: ?[+-] ?{term}){{0,6}}"
    guard=r"(?:IF v0 [<>] goal0 THEN )?" if "v0" in symbols and "goal0" in symbols else ""
    ops=rf"{guard}(?:KEEP|(?:ADD|SET) {expression}|SCALE {NUMBER})"
    return " ?"+" ?; ?".join(f"u{i} {ops}" for i in range(dims))+" ?"


def pattern(symbols,unit_name,dims):
    return build_pattern(tuple(sorted(symbols.items())),unit_name,dims)


class Compiler:
    def __init__(self,program,symbols,unit_name,dim,grammar=True):
        if not isinstance(program,str) or len(program)>550 or any(z in program for z in "\r\n#"):
            raise PhysicsError("Invalid correction length or line break.")
        if grammar and not re.fullmatch(pattern(symbols,unit_name,dim),program):
            raise PhysicsError("Correction does not satisfy the declared grammar or command units.")
        lines=program.split(";")
        if len(lines)!=dim:
            raise PhysicsError("Each actuator must have one statement.")
        defs=[]
        self.dependencies=set()
        self.operations=[]
        for i,text in enumerate(lines):
            guard=""
            form=text.strip()
            if " THEN " in form:
                form,body=form.split(" THEN ",1)
                cap=re.fullmatch(r"(u\d) IF (v0 [<>] goal0)",form)
                if cap is None:
                    raise PhysicsError("Bad guard.")
                label,guard=cap.groups()
                form=label+" "+body
            items=form.split(maxsplit=2)
            if len(items)<2 or items[0]!=f"u{i}" or items[1] not in ("KEEP","ADD","SET","SCALE"):
                raise PhysicsError("Only the declared actuator is writable.")
            kind=items[1]
            rhs=items[2] if len(items)==3 else ""
            if kind=="KEEP":
                if rhs:
                    raise PhysicsError("KEEP does not take an expression.")
                rhs=f"u{i}"
            elif kind=="ADD":
                rhs=f"u{i} + ({rhs})"
            elif kind=="SCALE":
                rhs=f"u{i} * ({rhs})"
            if guard:
                rhs=f"select({guard}, {rhs}, u{i})"
            defs.append(f"EXACT corrected{i}[{unit_name}] = {rhs}")
            self.operations.append(kind)
        declared=[f"INPUT {name}[{value}]" for name,value in symbols.items()]
        checked=Program("\n".join([*declared,*defs]))
        self.dependencies={k for value in checked.dependencies.values() for k in value}
        # Keep a harmless typed sensor for a general program with no reads.
        kept=self.dependencies or {next(iter(symbols))}
        self.code=Program("\n".join([*(f"INPUT {name}[{symbols[name]}]" for name in sorted(kept)),*defs]))
        self.dim=dim

    def __call__(self,values):
        with np.errstate(divide="raise",invalid="raise",over="raise"):
            result=self.code({k:np.asarray(values[k]) for k in self.code.inputs})
        ans=np.stack([result[f"corrected{i}"] for i in range(self.dim)],axis=-1)
        if not np.isfinite(ans).all():
            raise PhysicsError("Non-finite correction.")
        return ans


def identity(dim):
    return "; ".join(f"u{i} KEEP" for i in range(dim))
