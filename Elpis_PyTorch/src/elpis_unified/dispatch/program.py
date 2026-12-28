"""Supervision only: the labelled operation program of every transaction, derived from the episode's gold memory
annotations and programs, followed as an expert pointer (DAgger style). Nothing here is reachable from autonomous
execution; the executor imposes a labelled operation only with probability ``force_ops``.
"""
from __future__ import annotations

import dataclasses

import torch

from ..native.engine import segment_targets
from ..native.tasks import COMPUTED, FINISH, QUERY, REFINE as GOAL_REFINE, REVISE as GOAL_REVISE, STORE, UNRESOLVED
from ..si.tasks import AGAIN, COMPARE
from .banks import ACT, BIND, ERASE, MISS, OBSERVE, RECALL, REFINE, REVISE, WRITE
from .native_env import COMMIT_SOURCE

# families whose answer is computed from retrieved evidence: the program refines the hypothesis after each observation
REFINE_FAMILIES = (*COMPUTED, 'counted', 'walk')
RETRIEVED = 2                                          # the ERSA value source taken from the observed record
LENGTH = 48
# identity relabeling (training only): name bytes move within the names and bytes no task alphabet or held-out set uses
NAME_BYTES = tuple(range(65, 89))
FREE_BYTES = tuple(range(1, 32)) + tuple(range(123, 144)) + tuple(range(0xCA, 0xD0))


def relabel(ep, generator: torch.Generator):
    """A consistent random relabeling of the identity bytes in bytes, pages, answers and programs."""
    pool = torch.tensor(NAME_BYTES + FREE_BYTES)
    table = torch.arange(256)
    table[list(NAME_BYTES)] = pool[torch.randperm(len(pool), generator=generator)[:len(NAME_BYTES)]]

    def bytes_of(v):
        return table[v.long()].to(v.dtype)

    def pages_of(p):
        if p is None:
            return None
        out = p.clone()
        out[..., 8:] = bytes_of(p[..., 8:])
        return out
    return dataclasses.replace(ep, x=bytes_of(ep.x), y=bytes_of(ep.y), pages=pages_of(ep.pages),
                               pages2=pages_of(ep.pages2), goal_key=bytes_of(ep.goal_key))


def relevant(ep) -> torch.Tensor:
    """Positions with a scored answer or a labelled memory operation."""
    ops = ep.ops
    return ep.mask | ((ops['write'] | ops['erase'] | ops['read']) & ep.memory_care)


def included(ep, filler: float, generator: torch.Generator) -> torch.Tensor:
    """Training subsample: every relevant position and a fraction of the others."""
    keep = relevant(ep)
    return keep | (torch.rand(ep.x.shape, generator=generator) < filler)


class Teacher:
    """``next_op`` returns the program's next operation per row (-1: unsupervised); arguments are the labels of the
    pointed step. The pointer advances only when the executed operation and its arguments are right."""

    def __init__(self, env, ep, refine: tuple = REFINE_FAMILIES):
        B, T = ep.x.shape
        N = B * T
        self.op = torch.full((N, LENGTH), -1)
        self.key = torch.zeros(N, LENGTH, 16, dtype=torch.long)
        self.source = torch.zeros(N, LENGTH, dtype=torch.long)       # ERSA key or read source
        self.value = torch.zeros(N, LENGTH, dtype=torch.long)
        self.ptr = torch.zeros(N, dtype=torch.long)
        self.question = (ep.mask & ep.engage).reshape(N)
        status = ep.status.reshape(N).long()
        self.y = ep.y.reshape(N).long()
        self.compute = ep.compute.reshape(N).clone()
        self.scored = ep.mask.reshape(N) & (status == 0)
        self.retain = self.scored & self.question                 # answers to questions are carried forward
        ops = {k: v.tolist() for k, v in ep.ops.items()}
        care, mask, question = ep.memory_care.tolist(), ep.mask.tolist(), (ep.mask & ep.engage).tolist()
        goals, keys, x = ep.goal_op.tolist(), ep.goal_key, ep.x.tolist()
        family = ep.family
        refine_after = family in refine
        for r in range(B):
            for t in range(T):
                i = r * T + t
                if not bool(env.include[i]):
                    continue
                steps = []                                           # (op, key, source, value)
                memory = bool(ops['write'][r][t] or ops['erase'][r][t] or ops['read'][r][t])
                if care[r][t]:
                    if ops['write'][r][t]:
                        value = int(ops['value'][r][t])
                        if value == RETRIEVED:
                            steps.append((OBSERVE, [x[r][t]] * 16, 0, 0))
                        steps.append((WRITE, None, int(ops['key'][r][t]), value))
                    if ops['erase'][r][t]:
                        steps.append((ERASE, None, int(ops['key'][r][t]), 0))
                    if ops['read'][r][t]:
                        steps.append((RECALL, None, int(ops['read_key'][r][t]), 0))
                if question[r][t]:
                    if family == 'again' and x[r][t] == AGAIN:
                        steps.append((RECALL, None, COMMIT_SOURCE, 0))
                        self.compute[i] = False                      # the answer is the recalled commitment
                    if family == 'compare_prev' and t > 0 and x[r][t - 1] == COMPARE:
                        steps.append((RECALL, None, COMMIT_SOURCE, 0))
                    for j, goal in enumerate(goals[r][t]):
                        if goal < 0:
                            break
                        if goal == QUERY:
                            steps.append((OBSERVE, keys[r, t, j].tolist(), 0, 0))
                            if refine_after:
                                steps.append((REFINE, None, 0, 0))
                        else:
                            steps.append(({STORE: BIND, GOAL_REFINE: REFINE, GOAL_REVISE: REVISE, FINISH: ACT,
                                           UNRESOLVED: MISS}[goal], None, 0, 0))
                elif mask[r][t] or care[r][t] or not memory:
                    steps.append((ACT, None, 0, 0))
                for k, (op, key, source, value) in enumerate(steps[:LENGTH]):
                    self.op[i, k] = op
                    self.source[i, k], self.value[i, k] = source, value
                    if key is not None:
                        self.key[i, k] = torch.tensor(key)

    def _gold(self, rows) -> torch.Tensor:
        ptr = self.ptr[rows]
        gold = self.op[rows, ptr.clamp_max(LENGTH - 1)]
        return torch.where(ptr < LENGTH, gold, -1)

    def next_op(self, rows: torch.Tensor, env) -> torch.Tensor:
        for _ in range(8):                       # steps that can no longer be executed are skipped
            gold = self._gold(rows)
            legal = env.legal(rows).gather(1, gold.clamp_min(0)[:, None])[:, 0]
            skip = (gold >= 0) & ~legal & (gold != OBSERVE)
            ptr = self.ptr[rows].clamp_max(LENGTH - 1)
            skip |= (gold == WRITE) & (self.value[rows, ptr] == RETRIEVED) & ~env.has[rows] & (env.reads[rows] > 0)
            if not skip.any():
                break
            self.ptr[rows[skip]] += 1
        wanted = gold == OBSERVE
        if wanted.any():                        # a key that cannot be composed from what is visible: report missing
            at = wanted.nonzero()[:, 0]
            r = rows[at]
            content, mask = env.observe_candidates(r)
            _, available = segment_targets(content, mask, self.key[r, self.ptr[r].clamp_max(LENGTH - 1)])
            gold[at[~available | (env.reads[r] >= env.cfg.max_reads)]] = MISS
        return gold

    def category(self, rows: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        return gold + 16 * self.question[rows].long()

    def arguments(self, op: str, rows: torch.Tensor, match: torch.Tensor, env):
        ptr = self.ptr[rows].clamp_max(LENGTH - 1)
        if op == 'observe':
            return match, {'key': self.key[rows, ptr]}
        if op == 'write':
            return match, {'key_src': self.source[rows, ptr], 'value_src': self.value[rows, ptr]}
        if op == 'erase':
            return match, {'key_src': self.source[rows, ptr]}
        if op == 'recall':
            return match, {'read_src': self.source[rows, ptr]}
        if op == 'act':
            return match, {'y': self.y[rows], 'compute': self.compute[rows], 'scored': self.scored[rows],
                           'retain': self.retain[rows], 'question': self.question[rows]}
        return None

    def advance(self, rows: torch.Tensor, choice: torch.Tensor, env) -> None:
        right = (choice == self._gold(rows)) & env.arg_right[rows]
        self.ptr[rows[right]] += 1
