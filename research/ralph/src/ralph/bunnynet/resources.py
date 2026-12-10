"""Explicit resource bounds for BunnyNet verification and state transitions.

A rational algorithm's cost is not characterized by matrix dimensions alone: the
bit length of numerators and denominators can grow during elimination. Every
exact routine therefore charges a ``Meter`` for scalar operations and checks the
bit size of the values it produces. Exhausting a bound raises
``ResourceExhausted``. Callers map that to the RESOURCE_EXHAUSTED disposition,
which is never a statement about mathematical feasibility.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from fractions import Fraction
import hashlib


class ResourceExhausted(Exception):
    """A declared resource bound was reached. Not evidence of infeasibility."""

    def __init__(self, resource: str, limit: int, observed: int):
        super().__init__(f"{resource} bound {limit} exceeded ({observed})")
        self.resource = resource
        self.limit = limit
        self.observed = observed


@dataclass(frozen=True)
class ResourcePolicy:
    """Bounds for one BunnyNet instance. All fields are positive integers.

    max_rational_bits bounds each numerator and each denominator; max_transient_bits
    bounds the summed bit size of one intermediate matrix (a proxy for transient memory);
    max_operations bounds scalar arithmetic operations within one metered call.
    """

    max_dimension: int = 64
    max_observations: int = 4096
    max_partitions: int = 64
    max_models: int = 32
    max_retained_blocks: int = 256
    max_representation_bytes: int = 1 << 20
    max_rational_bits: int = 4096
    max_operations: int = 20_000_000
    max_transient_bits: int = 1 << 26
    max_reasoning_iterations: int = 64
    max_acquisitions: int = 32
    max_sqrt_refinements: int = 48

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"resource bound {f.name} must be a positive int")

    def canonical(self) -> str:
        return ";".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()


DEFAULT_POLICY = ResourcePolicy()


class Meter:
    """Counts scalar operations and checks operand sizes for one metered call."""

    def __init__(self, policy: ResourcePolicy = DEFAULT_POLICY):
        if not isinstance(policy, ResourcePolicy):
            raise TypeError("ResourcePolicy required")
        self.policy = policy
        self.operations = 0
        self.max_bits_seen = 0
        self.max_transient_seen = 0

    def charge(self, n: int = 1) -> None:
        self.operations += n
        if self.operations > self.policy.max_operations:
            raise ResourceExhausted("operations", self.policy.max_operations, self.operations)

    def scalar(self, x: Fraction) -> Fraction:
        bits = max(x.numerator.bit_length(), x.denominator.bit_length())
        if bits > self.max_bits_seen:
            self.max_bits_seen = bits
        if bits > self.policy.max_rational_bits:
            raise ResourceExhausted("rational_bits", self.policy.max_rational_bits, bits)
        return x

    def matrix(self, rows) -> None:
        total = 0
        for row in rows:
            for x in row:
                bits = max(x.numerator.bit_length(), x.denominator.bit_length())
                if bits > self.max_bits_seen:
                    self.max_bits_seen = bits
                if bits > self.policy.max_rational_bits:
                    raise ResourceExhausted("rational_bits", self.policy.max_rational_bits, bits)
                total += x.numerator.bit_length() + x.denominator.bit_length()
        if total > self.max_transient_seen:
            self.max_transient_seen = total
        if total > self.policy.max_transient_bits:
            raise ResourceExhausted("transient_bits", self.policy.max_transient_bits, total)

    def dimension(self, n: int, what: str = "dimension") -> None:
        if n > self.policy.max_dimension:
            raise ResourceExhausted(what, self.policy.max_dimension, n)

    def report(self) -> dict:
        return {"operations": self.operations, "max_rational_bits": self.max_bits_seen,
                "max_transient_bits": self.max_transient_seen}


def meter_or_default(meter: Meter | None) -> Meter:
    return Meter() if meter is None else meter
