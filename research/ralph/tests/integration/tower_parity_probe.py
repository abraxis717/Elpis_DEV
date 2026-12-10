"""Disabled-path and shadow-mode parity probe for the Elpis PyTorch Tower (R9E: BN-C17, BN-C19).

Run as a script with an explicit PYTHONPATH naming research/ralph/src and research/pytorch/src.
The probe never changes sys.path. Modes:

  baseline       RALPH is never imported; at the end the probe asserts no ralph module is loaded.
  disabled       RALPH (BunnyNet, both numerical backends, the controller and the integration
                 modules) is imported before the Tower is built, and no observer exists.
  shadow         a ShadowObserver copies the trace after every Session cycle and RALPH deliberates
                 (an exact plan over BunnyNet design states and one admission assessment); then the
                 Tower state is digested, so a mutation by either would show in the digest.
  shadow_sparse  the observer copies only the first and the last cycle of each session.

``--violate`` (shadow mode only) makes the observer break the contract on purpose, to show the
probe detects it: ``check`` calls ``Session.check()`` after each observation (it counts revision
checks), ``state`` adds 1e-3 to the first ERSA cell in place. Neither exists in RALPH itself.

Output: one JSON object. ``tower`` holds section digests of what the Tower owns: parameter names
and values, state_dict keys and tensors, every cycle's logits, prediction, full trace (path,
steps, termination, proof_status, commitment), ERSA recurrent state, context clock and Session
counters, typed commitments, a joint training step's gradients and updated parameters, the
serialized checkpoint and the process-independent part of the model revision. ``ralph`` holds
what the observer saw. Parity holds when ``tower`` is identical across modes.

External clock (BN-C19): ``hop_clocks`` runs the same inputs with 1, 3 and 8 reasoning hops on a
12-page archive. Reasoning hops are internal actions; the token clock must not depend on them.

Fixtures are synthetic and the weights are random. The typed fixture uses Tower seed 1, found by
a search over seeds 0..11, because with those random weights the first two hops follow the
declared root-to-terminal chain and the span pointer lands on the witness, so LiveCommit stops
APRA with CONTROL_STOP and the Session reports VERIFIED_COMMIT. That exercises the commitment
path for the parity comparison; it is not a competence result. Seed 3 on the same fixture ends
with HOP_BUDGET and an UNVERIFIED trace, which covers the other branch.
"""
import argparse
import hashlib
import io
import json
import sys

MODES = ("baseline", "disabled", "shadow", "shadow_sparse")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=MODES, required=True)
ap.add_argument("--violate", choices=("none", "check", "state"), default="none")
ARGS = ap.parse_args()
MODE = ARGS.mode
if ARGS.violate != "none" and MODE != "shadow":
    raise SystemExit("--violate needs --mode shadow")

if MODE != "baseline":
    # Import every RALPH layer before the Tower exists, so an import-time side effect would show.
    import ralph  # noqa: F401
    import ralph.bunnynet  # noqa: F401
    import ralph.bunnynet.numerical  # noqa: F401
    import ralph.controller  # noqa: F401
    import ralph.decision  # noqa: F401
    import ralph.evidence  # noqa: F401
    from ralph.integration.tower_contract import ContractViolation
    from ralph.integration.tower_shadow import (CALIBRATED_BY_DECLARATION, NeuralScoreRefused, ScoreCalibration,
                                                ShadowObserver, score_evidence)
    from ralph.bunnynet.contracts import BiasModel
    from ralph.contracts import Act
    from ralph.controller import AcquisitionProblem, Belief, PlanningOracle
    from ralph.decision import plan
    from ralph.scenarios import s3_complementarity

import torch
from elpis_tower.config import Geometry
from elpis_tower.architectures.hybrid import Tower
from elpis_tower.components.apra import StopPolicy
from elpis_tower.components.reuse import ReusePolicy
from elpis_tower.runtime.session import Session
from elpis_tower.training.objectives import EvidenceLabels, forward_episode, loss

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(7)

PAGE = 32
GEOMETRY = Geometry(dim=16, layers=1, heads=2, key=4, value=4, conv=2, local_width=32, expert_width=16, chunk=8)
ARCHIVE = torch.arange(4 * PAGE).reshape(1, -1) % 97 + 32
LONG_ARCHIVE = (torch.arange(12 * PAGE).reshape(1, -1) * 7) % 89 + 33
QUERY = torch.tensor([[41, 42, 43, 44, 45, 46, 47, 48, 49]])


def _page(text: str) -> bytes:
    b = text.encode("ascii")
    assert len(b) <= PAGE
    return b + b" " * (PAGE - len(b))


TYPED_ARCHIVE = torch.tensor([list(b"".join((_page("Key ABCDE links to FGHIJ"),
                                              _page("FGHIJ color: AAAAAAAAAAA size: S"),
                                              _page("Key KLMNO links to PQRST"))))], dtype=torch.long)
TYPED_QUERY = torch.tensor([list(b"Key ABCDE color: ")], dtype=torch.long)


def tdig(t) -> tuple:
    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return ("T", str(t.dtype), tuple(t.shape), hashlib.sha256(raw).hexdigest())


def canon(x):
    if isinstance(x, torch.Tensor):
        return tdig(x)
    if isinstance(x, dict):
        return tuple(sorted((str(k), canon(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(canon(v) for v in x)
    return x


def sha(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()


def clock(s):
    if s.closed:
        return ("CLOSED",)
    return (s.raw.position, s.raw.oldest, s.s.position, s.evidence_end, tuple(s.roles))


def counters(s):
    return tuple(getattr(s, k) for k in ("revision_checks", "query_reads", "anchor_updates", "ingress_calls",
                                         "reasoning_refreshes", "reasoning_reuses", "scrolls"))


def ersa(s):
    if s.closed:
        return ("CLOSED",)
    return (s.s.position, canon(s.s.cells), canon(s.s.tails))


class Deliberation:
    """RALPH's internal reasoning between Tower cycles: an exact plan and one admission assessment."""

    def __init__(self):
        sc = s3_complementarity()
        self.bn = sc.fresh()
        self.query = sc.query()
        self.problem = AcquisitionProblem(PlanningOracle(self.bn.state, sc.candidates, self.query), sc.rewards,
                                          sc.max_acquisitions)
        self.calls = 0
        self.clock_moves = 0
        self.plans = set()

    def __call__(self, s):
        before = clock(s)
        p = plan(self.problem, Belief())
        rep = self.bn.assess(self.query)
        self.calls += 1
        self.clock_moves += int(clock(s) != before)
        self.plans.add((str(p.value), p.action.name if isinstance(p.action, Act) else str(p.action), p.nodes,
                        rep.disposition.value))


class Run:
    """Records one session's cycles. In shadow modes the observer reads before the Tower is digested."""

    def __init__(self, name, observer, sparse_last=None, deliberation=None):
        self.name = name
        self.deliberation = deliberation
        self.rows = []
        self.clocks = []
        self.observer = observer
        self.sparse_last = sparse_last
        self.refusals = []
        self.summaries = []

    def cycle(self, s, label, logits=None):
        if self.observer is not None and (self.sparse_last is None or label in ("init", self.sparse_last)):
            try:
                self.observer.observe(s, f"{self.name}:{label}")
                if self.deliberation is not None:
                    self.deliberation(s)
                if ARGS.violate == "check":
                    s.check()
                elif ARGS.violate == "state":
                    s.s.cells[0].add_(1e-3)
            except ContractViolation as exc:
                self.refusals.append((label, str(exc)))
        self.clocks.append((label, clock(s)))
        t = None if s.closed else s.trace
        self.summaries.append((label, None if t is None else (t["termination"], t["proof_status"],
                                                               (t.get("commitment") or {}).get("status"), list(t["path"]))))
        self.rows.append((label, None if logits is None else tdig(logits), None if s.closed else s.pred,
                          canon(s.trace), ersa(s), clock(s), counters(s)))


def run_main(m, observer, sparse, deliberation):
    r = Run("main", observer, "user" if sparse else None, deliberation)
    with torch.no_grad():
        s = Session(m, ARCHIVE, QUERY, capacity=1048576, hops=3, instruction_positions=32)
        r.cycle(s, "init", s.initial)
        y = s.consume(torch.tensor([[s.pred]]), "GENERATED")
        r.cycle(s, "decode", y)
        y = s.ingest(torch.full((1, 32), 77, dtype=torch.long), "TOOL")
        r.cycle(s, "tool", y)
        ids, visits, records = s.select(QUERY)  # the Tower harness's own read, the same in every mode
        r.rows.append(("select", canon(ids), canon(visits), canon(records), clock(s), counters(s)))
        r.rows.append(("seal", s.seal_archive(), clock(s), counters(s)))
        r.rows.append(("scroll", s.scroll_archive(64), clock(s), counters(s)))
        r.cycle(s, "scrolled")  # trace is None after a scroll: the observer must refuse
        y = s.ingest(QUERY, "USER")
        r.cycle(s, "user", y)
        s.close()
        r.cycle(s, "closed")  # the observer must refuse a closed session
    return r


def run_typed(m, name, observer, sparse, deliberation):
    r = Run(name, observer, "decode" if sparse else None, deliberation)
    with torch.no_grad():
        s = Session(m, TYPED_ARCHIVE, TYPED_QUERY, capacity=1048576, hops=3, instruction_positions=0)
        r.cycle(s, "init", s.initial)
        r.rows.append(("typed_commit", canon(s.typed_commit())))
        y = s.consume(torch.tensor([[s.pred]]), "GENERATED")
        r.cycle(s, "decode", y)
        s.close()
    return r


def run_reuse(m, observer, sparse, deliberation):
    r = Run("reuse", observer, "gen3" if sparse else None, deliberation)
    with torch.no_grad():
        s = Session(m, ARCHIVE, QUERY, capacity=1048576, hops=3, instruction_positions=32,
                    reuse_policy=ReusePolicy(stride=2), stop_policy=StopPolicy(min_hops=1, threshold=0.55))
        r.cycle(s, "init", s.initial)
        for i in range(4):
            y = s.consume(torch.tensor([[s.pred]]), "GENERATED")
            r.cycle(s, f"gen{i}", y)
        s.close()
    return r


def run_hops(m, observer, sparse, deliberation):
    """Same inputs, 1, 3 and 8 hops. Returns (rows per hop count, clocks per hop count, path lengths)."""
    rows, clocks, lengths = {}, {}, {}
    for hops in (1, 3, 8):
        r = Run(f"hops{hops}", observer, "user" if sparse else None, deliberation)
        with torch.no_grad():
            s = Session(m, LONG_ARCHIVE, QUERY, capacity=1048576, hops=hops, instruction_positions=32)
            r.cycle(s, "init", s.initial)
            y = s.consume(torch.tensor([[s.pred]]), "GENERATED")
            r.cycle(s, "decode", y)
            y = s.ingest(torch.full((1, 32), 77, dtype=torch.long), "TOOL")
            r.cycle(s, "tool", y)
            y = s.ingest(QUERY, "USER")
            r.cycle(s, "user", y)
            s.close()
        rows[hops], clocks[hops] = r.rows, r.clocks
        lengths[hops] = [len(t[3]) if t else 0 for _, t in r.summaries]
    return rows, clocks, lengths


def params(m):
    return tuple((n, tdig(p), p.requires_grad) for n, p in m.named_parameters())


def revision(m):
    t = m.training
    items = [(n, x._version, str(x.dtype), str(x.device), tuple(x.shape), x.requires_grad)
             for n, x in (*m.named_parameters(), *m.named_buffers())]
    return (t, tuple(items))


def training_step(m):
    m.train()
    pred, tr, stats = forward_episode(m, ARCHIVE, QUERY, torch.tensor([[65, 66]]), hops=4)
    total, parts, metrics = loss(m, pred, tr, torch.tensor([[65, 66, 67]]), EvidenceLabels((0, 32), 5, 1),
                                 archive_positions=ARCHIVE.numel())
    total.backward()
    grads = tuple((n, tdig(p.grad)) for n, p in m.named_parameters() if p.grad is not None)
    with torch.no_grad():
        for p in m.parameters():
            if p.grad is not None:
                p.sub_(0.01 * p.grad)
    m.zero_grad(set_to_none=True)
    m.eval()
    return dict(loss=tdig(total.detach()), counts=canon(metrics["counts"]), stats=canon(stats), grads=grads,
                grad_count=len(grads), updated=params(m))


def checkpoint(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def plain_only(x, depth=0):
    if depth > 12:
        return False
    if x is None or isinstance(x, (bool, int, float, str)):
        return True
    if isinstance(x, tuple):
        return all(plain_only(v, depth + 1) for v in x)
    if hasattr(x, "__dataclass_fields__"):
        return all(plain_only(getattr(x, f), depth + 1) for f in x.__dataclass_fields__)
    return False


def main():
    observer = ShadowObserver(limit=64) if MODE in ("shadow", "shadow_sparse") else None
    deliberation = Deliberation() if observer is not None else None
    sparse = MODE == "shadow_sparse"
    m = Tower(GEOMETRY, mode="DENSE_ACTIVE", target=300000, seed=3).eval()
    typed_commit_model = Tower(GEOMETRY, mode="DENSE_ACTIVE", target=300000, seed=1).eval()
    tower = dict(parameter_names=sha(tuple(n for n, _ in m.named_parameters())),
                 parameters=sha(params(m)),
                 parameter_count=sum(p.numel() for p in m.parameters()),
                 state_dict=sha(tuple((k, tdig(v)) for k, v in m.state_dict().items())),
                 state_dict_keys=sha(tuple(m.state_dict().keys())),
                 revision_before=sha(revision(m)))
    runs = [run_main(m, observer, sparse, deliberation),
            run_typed(typed_commit_model, "typed_seed1", observer, sparse, deliberation),
            run_typed(m, "typed_seed3", observer, sparse, deliberation), run_reuse(m, observer, sparse, deliberation)]
    for r in runs:
        tower[f"session_{r.name}"] = sha(r.rows)
    tower["clocks"] = sha([r.clocks for r in runs])
    hop_rows, hop_clocks, hop_lengths = run_hops(m, observer, sparse, deliberation)
    tower["session_hops"] = sha(hop_rows)
    tower["hop_clocks"] = sha(hop_clocks)
    tower["revision_after_sessions"] = sha(revision(m))
    step = training_step(m)
    tower["training_grads"] = sha(step["grads"])
    tower["training_grad_count"] = step["grad_count"]
    tower["training_loss"] = sha(step["loss"])
    tower["training_updated_parameters"] = sha(step["updated"])
    tower["checkpoint_sha256"] = checkpoint(m)
    tower["revision_after_training"] = sha(revision(m))
    tower["digest"] = sha(sorted((k, v) for k, v in tower.items()))
    out = dict(mode=MODE, violate=ARGS.violate, tower=tower, cycles={r.name: r.summaries for r in runs},
               hop_clock_invariant=hop_clocks[1] == hop_clocks[3] == hop_clocks[8],
               hop_path_lengths={str(h): v for h, v in hop_lengths.items()},
               hop_clocks=[list(map(str, c)) for c in hop_clocks[8]],
               hop_positions=[[c[1][0], c[1][2]] for c in hop_clocks[8]],
               main_clocks=[list(map(str, c)) for c in runs[0].clocks],
               ralph_loaded=sorted(k for k in sys.modules if k == "ralph" or k.startswith("ralph.")))
    if observer is not None:
        last = observer.records[-1]
        try:
            score_evidence(last, None, block_id="tower:score")
            refusal = "NOT_REFUSED"
        except NeuralScoreRefused as exc:
            refusal = exc.status
        with_steps = next(r for r in reversed(observer.records) if r.steps)
        cal = ScoreCalibration(source="tower:support", design_row=(1, 0), variance=4,
                               bias=BiasModel(((1,),), 1, "synthetic declaration for the probe only"),
                               justification="probe fixture: no calibration data exist; declared for the boundary test")
        block, prov, status = score_evidence(with_steps, cal, block_id="tower:score")
        out["ralph"] = dict(observer=observer.summary(), refusals={r.name: r.refusals for r in runs},
                            plain_records=all(plain_only(x) for x in observer.records),
                            score_without_calibration=refusal, score_with_calibration=status,
                            calibrated_block=block.canonical()[:96], provenance_bounded=prov.bounded,
                            calibrated_status_ok=status == CALIBRATED_BY_DECLARATION,
                            deliberation=dict(calls=deliberation.calls, clock_moves=deliberation.clock_moves,
                                              plans=sorted(deliberation.plans)))
    if MODE == "baseline":
        assert not out["ralph_loaded"], out["ralph_loaded"]
    print(json.dumps(out, sort_keys=True))


main()
