"""The event loop: every operation is chosen by the controller; the environment only enforces legality, runs the
chosen component and records its publications.

One *transaction* is everything needed to commit one byte. Transactions run as a batch; each keeps its own
controller state. An operation whose result depends on an earlier transaction's commitment (an ERSA recall in
batched episodes) suspends its row until the environment resolves it.

``teacher`` (training and diagnostics only) labels the next operation of each row and may force it; autonomous
execution passes none, so no label is reachable from this loop.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def run(controller, env, *, teacher=None, force_ops: float = 0.0, force_args: float | None = None,
        generator: torch.Generator | None = None, losses=None, trace: list | None = None,
        force_stop: tuple = (), state_ablation: str | None = None) -> torch.Tensor:
    """Run every transaction of ``env`` to completion. Returns the final controller states ``[n, width]``.

    ``force_ops`` is the probability that the labelled operation replaces the controller's choice at an event;
    ``force_args`` (default: the same draw) the probability that labelled arguments replace the component's.
    ``state_ablation``: 'reset' (every event starts from the initial state, without the objective), 'permute'
    (states are exchanged between rows of the same event) or 'no_latch' (the objective is never read)."""
    n = env.n
    state = controller.initial(n).to(env.dtype).clone()
    latch = torch.zeros_like(state)                       # the retained objective, written at each first event
    latched = torch.zeros(n, dtype=torch.bool)
    op_index = {name: i for i, name in enumerate(env.ops)}
    guard = getattr(env, 'rounds', 4 * env.max_events + 8)
    for _ in range(guard):
        rows = env.ready()
        if not len(rows):
            if env.resolve():
                continue
            break
        tokens, valid = env.tokens(rows)
        previous = state[rows]
        objective, held = latch[rows], latched[rows]
        if state_ablation == 'reset':                      # every event starts afresh, objective included
            previous = controller.initial(len(rows)).to(env.dtype)
            held = torch.zeros_like(held)
        elif state_ablation == 'permute' and len(rows) > 1:
            previous, objective = previous.roll(1, 0), objective.roll(1, 0)
        elif state_ablation == 'no_latch':
            held = torch.zeros_like(held)
        new_state, logits, h, hvalid = controller(previous, tokens, valid, objective, held)
        state = state.index_copy(0, rows, new_state.to(state.dtype))
        first = ~latched[rows]
        if first.any():
            latch = latch.index_copy(0, rows[first], new_state[first].to(latch.dtype))
            latched = latched.index_fill(0, rows[first], True)
            if hasattr(env, 'first_state'):                # an environment that retains objectives keeps it
                env.first_state(rows[first], new_state[first])
        legal = env.legal(rows)
        choice = logits.masked_fill(~legal, float('-inf')).argmax(-1)
        if teacher is not None and hasattr(teacher, 'peek'):     # diagnostics may condition on the learned choice
            teacher.peek(rows, choice)
        forced = torch.zeros(len(rows), dtype=torch.bool)
        args_forced = forced
        gold = None
        if teacher is not None:
            gold = teacher.next_op(rows, env)                      # [m] operation index; -1: unsupervised
            judged = (gold >= 0) & legal.gather(1, gold.clamp_min(0)[:, None])[:, 0]
            if losses is not None and judged.any():
                ce = F.cross_entropy(logits[judged].masked_fill(~legal[judged], -1e9), gold[judged], reduction='none')
                losses.add('operation', ce, teacher.category(rows, gold)[judged], rows=rows[judged])
            forced = judged & (torch.rand(len(rows), generator=generator) < force_ops)
            if force_stop:                                   # supplied termination only: end exactly when labelled
                stops = torch.tensor(force_stop)
                forced |= judged & (torch.isin(gold, stops) | torch.isin(choice, stops))
            choice = torch.where(forced, gold, choice)
            args_forced = forced if force_args is None else \
                (torch.rand(len(rows), generator=generator) < force_args) & (gold == choice)
        if trace is not None:
            trace.append({'rows': rows.clone(), 'choice': choice.clone(), 'gold': None if gold is None else gold.clone(),
                          'legal': legal.clone(), 'logits': logits.detach().clone(), 'state': new_state.detach().clone()})
        for op in choice.unique().tolist():
            take = (choice == op).nonzero()[:, 0]
            picked = rows[take]
            destination = env.destination(env.ops[op])
            u = None if destination is None else controller.destination(destination, h[take], hvalid[take])
            targets = None
            if teacher is not None:
                match = gold[take] == op
                targets = teacher.arguments(env.ops[op], picked, match, env)
            env.execute(env.ops[op], picked, u, targets, args_forced[take], losses)
        if teacher is not None:
            teacher.advance(rows, choice, env)
    env.close()
    return state
