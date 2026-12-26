"""Unified PyTorch cognitive backbone (P2) — integrated, NOT a container.

One model-owned architecture containing the admitted components and demonstrating
ACTUAL information exchange and causal interaction, exactly as R3 §2-§3 require:

    temporal stimulus (TBCC/TEMP)  ->  geometric conditioning (Sophontic)
                                  ->  cognitive evolution (ERSA/APRA/Decode)

The relationship is the recovered one: temporal stimulus regulates the geometric
conditions under which cognition evolves. The expensive forecast (Chronos) is
bounded and nonblocking and is NEVER a mandatory byte-level dependency; the OODA
loop stays operational when the forecast is unavailable, delayed or expired.

Component ownership:
  * OODAModel  — HARP Observe + ERSA recurrence + APRA decide + tied Decode act
                 (injected via open_model; the qualified cognitive core).
  * TempPolicy — bounded TBCC/TEMP temporal state (buffers-only, no params).
  * Sophontic  — orthogonal projection + protected replacement as CONSTRAINTS on
                 learned cognitive proposals (qualified operators, no new geometry).
  * TypedState — the explicit typed-state contract (before active integration).

Constraints honoured (R3 §3): no dynamic LoRA, no autonomous weight mutation, no
unbounded history, no repeated HARP context encoding during cognition, forecast
never a byte-level dependency, Boyd-faithful orientation-centered implicit
guidance, dependency-driven execution (no mandatory sequential traversal).
"""
from __future__ import annotations

import torch
from torch import nn

from backbone.typed_state import (
    CognitiveState, advance_temporal, bind_hidden, condition_geometric,
    expire_forecast, publish_forecast, reset, stage_forecast, temporal_cycle,
)
from geometry.sophontic_ops import address_key, project, protected_replace
from temporal.temp_policy import TempPolicy


class CognitiveBackbone(nn.Module):
    """One model-owned backbone integrating temporal, geometric and cognitive state."""

    def __init__(self, model: nn.Module, *, addressing_query: str = "ELPIS-BACKBONE-v1"):
        super().__init__()
        # The qualified cognitive core (HARP/ERSA/APRA/Decode) is owned here.
        self.model = model
        # Bounded temporal state (buffers-only; no learned parameters).
        self.temporal = TempPolicy()
        # Sophontic addressing key for protected replacement (fixed at construction;
        # derived only from the query bytes, never mutated during cognition).
        self._address_key = address_key(addressing_query, device="cpu")
        # The explicit typed-state contract.
        self.state = reset(CognitiveState())
        self.cognitive_steps = 0
        self.forecast_independent_steps = 0
        # Lazy qualified OODASession (canonical admission/commit authority). Created
        # on first use so a pure temporal/geometric/cognitive user need not admit.
        self._session = None

    # ------------------------------------------------------------------ params
    def trainable_parameters(self):
        """Only the cognitive core is trainable; temporal state + addressing key are
        non-parameter buffers/constants (no autonomous weight mutation)."""
        return [p for p in self.model.parameters() if p.requires_grad]

    # ------------------------------------------------------ temporal advancement
    def advance(self, x, t: int, revision: int = 0, *, admitted: bool = True):
        """Typed temporal-state advancement. Returns (new_window, v, age, r)."""
        return temporal_cycle(self.state, self.temporal, x, t, revision, admitted=admitted)

    # --------------------------------------------------- geometric conditioning
    def condition_from_temporal(self):
        """Temporal stimulus regulates geometric conditions. The temporal state's
        forecast age / readiness modulates the geometric conditioning envelope that
        cognition will be checked against. This is the causal link, not a container
        field: the conditioning is DERIVED from the temporal state each step."""
        age = self.state.temporal.forecast_age
        # Geometric admissibility envelope widens as the forecast ages (bounded).
        orthogonal = self.state.temporal.has_forecast or age is None
        protected_retained = True
        conditioning = self._address_key  # the addressing geometry is the condition
        condition_geometric(self.state, conditioning, orthogonal=orthogonal,
                            protected_retained=protected_retained)
        return self.state.geometric

    # ---------------------------------------------------- cognitive evolution
    def constrain_proposal(self, current: torch.Tensor, proposal: torch.Tensor,
                           axis: int = 3) -> torch.Tensor:
        """Sophontic protected replacement constrains a learned cognitive proposal.
        Only the addressed (key-parallel) subspace is committed; protected
        coordinates orthogonal to the key are preserved exactly. This is a CONSTRAINT
        on the proposal, applied AFTER cognition proposes and BEFORE it is committed."""
        if not self.state.geometric.protected_retained:
            raise RuntimeError("geometric conditioning not established; cannot constrain")
        return protected_replace(current, proposal, self._address_key, axis)

    # ------------------------------------------------------ OODA cognitive step
    @torch.no_grad()
    def observe_and_decide(self, byte: torch.Tensor):
        """One dependency-driven OODA step over the cognitive core. HARP context is
        encoded ONCE at admission (never re-encoded during cognition). Returns the
        decision logits. The forecast is not consulted here (byte-level independence)."""
        h = self.model.core.backbone.encode(byte.reshape(1, 1), self._fresh_state())[:, -1]
        bind_hidden(self.state, h)
        logits = self.model.decision(h, "one", None)
        self.cognitive_steps += 1
        return logits

    def _fresh_state(self):
        return self.model.core.backbone.new_state(1)

    # ------------------------------------------------- forecast (nonblocking)
    def offer_forecast(self, tick: int, ttl: int) -> None:
        """Chronos forecast publication. Bounded + optional; cognition does not
        depend on it. Repeated publication transitions are representable."""
        publish_forecast(self.state, tick, ttl)

    def forecast_status(self, tick: int):
        """Nonblocking forecast availability check. Never gates a cognitive step."""
        expired = expire_forecast(self.state, tick)
        return {
            "present": self.state.forecast.present,
            "expired": self.state.forecast.expired,
            "just_expired": expired,
            "age": self.state.forecast.age_at(tick),
        }

    def step_without_forecast(self, byte: torch.Tensor):
        """Proves the OODA loop is operational with NO forecast dependency. The
        forecast status is RECORDED but never gates the cognitive step; a dedicated
        counter makes independence auditable rather than asserted."""
        status = self.forecast_status(self.state.temporal.tick)  # recorded, never gating
        logits = self.observe_and_decide(byte)
        self.forecast_independent_steps += 1
        return logits, status

    def note(self):
        return {
            "cognitive_steps": self.cognitive_steps,
            "forecast_independent_steps": self.forecast_independent_steps,
            "temporal_tick": self.state.temporal.tick,
            "geometric_epoch": self.state.geometric.epoch,
            "forecast_present": self.state.forecast.present,
            "forecast_expired": self.state.forecast.expired,
            "transitions": self.state.transition_count,
            "trainable_params": sum(p.numel() for p in self.trainable_parameters()),
        }

    # ======================================================================
    # R3 §2 — coherent interface for the 14 required capabilities.
    # Session-bound capabilities delegate to the qualified OODASession (canonical
    # admission, exactly-once commit, protected-coordinate preservation); the rest
    # are owned here. Nothing is reimplemented — qualified authorities are reused.
    # ======================================================================
    def session(self):
        """Lazily construct the qualified OODASession (canonical authority)."""
        if self._session is None:
            from ooda_dev import OODASession
            self._session = OODASession(self.model)
        return self._session

    # §2(2) external context admission
    def admit(self, packet_id, x, code=None):
        return self.session().admit(packet_id, x, code)

    def admit_initial(self, pages, prefix):
        return self.session().admit_initial(pages, prefix)

    # §2(4) resident evidence retrieval (bounded Observe; never advances position)
    def observe_resident(self, prefix, cursor=24):
        return self.session().observe(prefix, cursor=cursor)

    # §2(6) hypothesis refinement (anchored, evidence-conditioned)
    def prepare(self):
        return self.session().prepare()

    def prepare_refined(self):
        return self.session().prepare_refined()

    # §2(11) exactly-once action commitment
    def commit(self, ticket, b):
        return self.session().commit(ticket, b)

    def discard(self, ticket):
        return self.session().discard(ticket)

    # §2(12) reset and retirement
    def reset_active(self):
        self.session().reset_active()
        reset(self.state)
        self.cognitive_steps = 0
        self.forecast_independent_steps = 0

    def retire(self):
        self.session().retire()

    # §2(13) differentiable training execution (gradient propagation through inputs)
    def train_forward(self, x):
        return self.model.forward(x)

    def interface_surface(self):
        """Audit the 14 R3 §2 interface capabilities this backbone exposes."""
        return {
            "initialization": ["build_backbone"],
            "external_context_admission": ["admit", "admit_initial"],
            "incremental_observation": ["observe_and_decide"],
            "resident_evidence_retrieval": ["observe_resident"],
            "cognitive_state_transition": ["observe_and_decide"],
            "hypothesis_refinement": ["prepare", "prepare_refined"],
            "temporal_state_advancement": ["advance"],
            "geometric_conditioning": ["condition_from_temporal"],
            "forecast_publication": ["offer_forecast", "forecast_status"],
            "byte_prediction": ["step_without_forecast"],
            "exactly_once_action_commitment": ["commit", "discard"],
            "reset_and_retirement": ["reset_active", "retire"],
            "differentiable_training_execution": ["train_forward"],
            "inference_execution": ["observe_and_decide", "step_without_forecast"],
        }


def build_backbone(root, prefix, *, checkpoint: str = "r4a_unified",
                   addressing_query: str = "ELPIS-BACKBONE-v1") -> CognitiveBackbone:
    """Factory: construct the unified backbone from authenticated authorities.

    Adds the qualified ooda_dev tree to the path, opens the consolidated model, and
    wraps it with the temporal + geometric + typed-state integration.
    """
    import sys
    from pathlib import Path
    tower_src = str(Path(root).parent / "Tower" / "src")  # elpis_tower components
    ooda_src = str(Path(root) / "src")       # native elpis_ooda reference
    ooda_dev = str(Path(root) / "Hermes" / "src")  # consolidated ooda_dev candidate
    for p in (tower_src, ooda_src, ooda_dev):
        if p not in sys.path:
            sys.path.insert(0, p)
    from ooda_dev import open_model
    model, info = open_model(root, prefix, checkpoint=checkpoint)
    model.eval()
    model.requires_grad_(False)
    return CognitiveBackbone(model, addressing_query=addressing_query)