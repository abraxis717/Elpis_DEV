"""R20M0C: verified, volatile, read-only execution bridge to authentic R20L source.

The adapter loads only SHA-pinned parent modules from a source archive extracted
inside the caller's /dev/shm workdir. It is a MECHANICAL seam check, not a
frozen trained-controller evaluation. No generative private state is passed to
the public-only view. This module must never be imported by the native runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
import hashlib
import importlib
import io
import json
import math
import os
import sys
import tempfile
import zipfile
from typing import Any, Iterator

from .native_seam_inventory import inspect_seam, FILES

# Values independently reported by R20M0B on Ouroboros after verifying the
# exact R20L outer archive hash. Per-member hashes prevent seam substitution.
PINS = {
 'frozen_src/r20c_core.py':'5ad8140121827a2d5d66c264557a69916bf9509b79b24e5eaf0f27eceb4839d2',
 'frozen_src/r20c_data.py':'8cde5cf8931cc5029b101bbaf5b6cb039a12f92c894ec6f0325589854e501137',
 'frozen_src/r20c_experiment.py':'f010ee298c376d13e671fe3c2262f0da72a8f1b6a2c0e6fba9e4fae87b5f7dd8',
 'frozen_src/r20j_env.py':'c0288c927634c98c247ed816d28fc1d6058921cf2cb2dff27f90501a7da1d01e',
 'frozen_src/r20j_policy.py':'b98b5f5d363dd99db85805aebc77ccdf1c1581476dba3989f9a2375cfa2dcc9b',
 'frozen_src/r20j_experiment.py':'d19c709b1aa6a1ea482d675afe44730e0b4980f15eb934c47f73933fe396991d',
 'frozen_src/r20k_dominance.py':'c4710ed3b1de11ae2148e7ed116096e220769185a963be6e32410f80c12ff4d7',
 'src/r20l_consistent.py':'97e5b2f85c4bca66571a5f1e17577992b7e519728d80071548d766a4df1006f0',
}
MODULE_NAMES=('r20c_core','r20c_data','r20c_experiment','r20j_env','r20j_policy','r20j_experiment','r20k_dominance','r20l_consistent')
MAX_TOTAL_UNPACKED=1_000_000


def verify_seam(path: str) -> dict:
    report=inspect_seam(path)  # outer SHA, ZIP bounds, AST parse, all 8 members
    names={f['file'] for f in report['files']}
    if names != set(PINS):
        raise ValueError('parent source member list changed')
    for member in report['files']:
        if member['sha256'] != PINS[member['file']]:
            raise ValueError('pinned parent module mismatch: '+member['file'])
    return report


def source_map(path: str) -> dict[str, bytes]:
    verify_seam(path)
    z=zipfile.ZipFile(path,'r')
    out={k:z.read(k) for k in PINS}
    if sum(map(len,out.values()))>MAX_TOTAL_UNPACKED:
        raise ValueError('extracted parent modules exceed bound')
    for name,buf in out.items():
        if hashlib.sha256(buf).hexdigest()!=PINS[name]:
            raise ValueError('second-check member mismatch: '+name)
    return out


@contextmanager
def pinned_parent(path: str, *, workspace: str) -> Iterator[dict[str,Any]]:
    """Import authenticated frozen parent into a temporary isolated namespace.

    workspace is a disposable /dev/shm tree owned by caller. Forbid any other
    root. Python module loading has normal import side effects, so only execute
    this bridge with the EXACT SHA-pinned original archive, never arbitrary ZIP.
    """
    work=Path(workspace).resolve(strict=True)
    if work != Path('/dev/shm') and Path('/dev/shm') not in work.parents:
        raise ValueError('native temporary workspace must be in /dev/shm')
    sources=source_map(path)
    with tempfile.TemporaryDirectory(prefix='native_pinned_',dir=str(work)) as d:
        root=Path(d)
        for member,buf in sources.items():
            target=root/member
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(buf)
        paths=[str(root/'src'),str(root/'frozen_src'),str(root)]
        for mod in MODULE_NAMES:
            if mod in sys.modules:
                raise RuntimeError('parent module already in process: '+mod)
        sys.path[:0]=paths
        try:
            # Importing the published source is an explicit *trusted pinned*
            # operation. Only its exact authenticated bytes are executed.
            modules={name:importlib.import_module(name) for name in MODULE_NAMES}
            for name,obj in modules.items():
                f=Path(obj.__file__).resolve(strict=True)
                if root not in f.parents:
                    raise RuntimeError('module import escaped pinned parent: '+name)
            yield modules
        finally:
            for name in MODULE_NAMES:
                sys.modules.pop(name,None)
            for item in paths:
                if item in sys.path:sys.path.remove(item)


def tensor_digest(module) -> str:
    """Hash all parameter/buffer values, independent of artifact serialization."""
    h=hashlib.sha256()
    for name,x in sorted(module.state_dict().items()):
        arr=x.detach().cpu().contiguous()
        h.update(name.encode('utf8')+b'\x00')
        h.update(str(tuple(arr.shape)).encode('ascii')+b'\x00')
        h.update(str(arr.dtype).encode('ascii')+b'\x00')
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def check_observed_event(scene, index:int, raw) -> tuple[int,str,float,int]:
    if not isinstance(raw,(tuple,list)) or len(raw)!=3:
        raise TypeError('native Scene.read must return (role,p,sign)')
    role,p,sign=raw
    if role not in ('A','B','N') or not isinstance(p,(int,float)) or not 0.5<=p<=1.0 or sign not in (-1,1):
        raise ValueError('invalid native public observation')
    if type(index) is not int or not 0<=index<scene.n:
        raise ValueError('invalid native source index')
    return index,role,float(p),int(sign)


def manual_replay(belief, observed:tuple, belief_input):
    """Replay exact chronological evidence using native step/input functions."""
    import torch
    width=belief.head.weight.shape[-1]
    h=torch.zeros((1,width),dtype=belief.head.weight.dtype,device=belief.head.weight.device)
    with torch.no_grad():
        for depth,(index,role,p,sign) in enumerate(observed):
            x=belief_input(role,p,sign,depth)
            if x.ndim!=2 or x.shape[0]!=1:
                raise AssertionError('native belief_input tensor shape changed')
            h=belief.step(h,x.to(dtype=h.dtype,device=h.device))
        margin=torch.tanh(belief.head(h)).item()
    return h[0].detach(),margin


@dataclass(frozen=True)
class PublicView:
    """A duck-typed native Scene facade containing NO private signs or latent A/B."""
    public: tuple
    reads: tuple
    cost: float
    read_set: frozenset
    @property
    def n(self):return len(self.public)
    def public_snapshot(self):return self.public,self.reads,self.cost


def public_view(scene):
    public,reads,cost=scene.public_snapshot()
    view=PublicView(tuple(public),tuple(reads),float(cost),frozenset(scene.read_set))
    if len(view.read_set)!=len(view.reads) or view.n!=scene.n:
        raise ValueError('native scene public snapshot inconsistent')
    return view


def q_extract(scene,belief,scorer,encode):
    import torch
    with torch.no_grad():
        feat,mask,term,choice=encode(scene,belief)
        q=scorer(feat).detach()
    if feat.ndim!=2 or mask.ndim!=1 or q.ndim!=1 or q.numel()!=mask.numel():
        raise AssertionError('native scorer feature/mask shape mismatch')
    if mask.dtype!=torch.bool:
        raise AssertionError('native action mask is not bool')
    if not bool(torch.isfinite(q).all()) or not math.isfinite(float(term)):
        raise AssertionError('nonfinite native Q/terminal values')
    if int(mask.sum().item()) > scene.n:
        raise AssertionError('read mask has out-of-range candidate')
    return feat.detach().clone(),mask.detach().clone(),q.detach().clone(),float(term),int(choice)


def compare_scene_and_public_view(scene,belief,scorer,policy_module,guard_module,joint_module):
    """The true native selector must operate identically on the public facade."""
    import torch
    view=public_view(scene)
    for s in (scene,view):
        f,m,q,t,c=q_extract(s,belief,scorer,policy_module.encode)
        if s is scene:ref=(f,m,q,t,c)
        else:
            rf,rm,rq,rt,rc=ref
            if not (torch.equal(f,rf) and torch.equal(m,rm) and torch.equal(q,rq) and t==rt and c==rc):
                raise AssertionError('private-scene versus public-only feature or Q mismatch')
    with torch.no_grad():
        a=policy_module.action(scene,belief,scorer,epsilon=0.0)
        b=policy_module.action(view,belief,scorer,epsilon=0.0)
        if (a[0],a[1])!=(b[0],b[1]):
            raise AssertionError('native action depends on private scene')
        for guard in (False,True):
            x=guard_module.proposed_move(scene,belief,scorer,guard=guard)
            y=guard_module.proposed_move(view,belief,scorer,guard=guard)
            if tuple(x)!=tuple(y):
                raise AssertionError('guarded native action depends on private scene')
        for mask_actions in (False,True):
            x=joint_module.joint_move(scene,belief,scorer,mask_actions=mask_actions)
            y=joint_module.joint_move(view,belief,scorer,mask_actions=mask_actions)
            if (x[0],x[1])!=(y[0],y[1]):
                raise AssertionError('joint action depends on private scene')
            for j in (3,4):
                if not torch.equal(x[j],y[j]):
                    raise AssertionError('native feasibility mask depends on private scene')
            if float(x[5])!=float(y[5]):
                raise AssertionError('joint terminal value changed on public-only view')
    return {'n':view.n,'reads':len(view.reads),'eligible':int(ref[1].sum().item()),
            'public_only_score_parity':'PASS','public_only_guard_parity':'PASS',
            'public_only_joint_parity':'PASS'}
