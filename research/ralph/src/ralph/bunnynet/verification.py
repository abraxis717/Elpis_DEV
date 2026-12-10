"""Sealed certificates for BunnyNet transitions and admissions.

A certificate binds one verification outcome to exact identities: the prior state,
the proposed state, the subject (transition or query, hence model, target and
representation), the estimator witness, the provenance terms, the declared
assumptions, the resource policy and the verifier version, together with the
obligations that were checked and their exact values.

A certificate is a record, not a source of trust:

* the seal is an HMAC under a key that lives only inside one TrustedVerifier object
  (one BunnyNet instance). It establishes which verifier issued the record, so a
  record built by a caller, copied from another instance or edited after issue is
  refused. It does not establish mathematical correctness;
* a digest establishes identity, not correctness;
* there is no caller-settable "verified" flag. Commit re-runs the trusted verifier on
  the live state and requires the re-derived record to equal the presented one, field
  by field. Only then is anything installed.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import hmac
import secrets

from .contracts import Disposition
from .exact import canonical

VERIFIER_VERSION = "bunnynet-exact-verifier/1"


@dataclass(frozen=True)
class Certificate:
    kind: str
    disposition: Disposition
    prior_digest: str
    proposed_digest: str
    subject_digest: str
    estimator_digest: str
    provenance_digest: str
    assumptions: tuple
    policy_digest: str
    verifier_version: str
    obligations: tuple
    seal: str = ""

    def payload(self) -> str:
        return "Certificate" + canonical(tuple((f.name, getattr(self, f.name)) for f in fields(self) if f.name != "seal"))

    def bound_fields(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("seal", "verifier_version")}


class TrustedVerifier:
    """Issues and authenticates certificates for exactly one BunnyNet instance."""

    def __init__(self, version: str = VERIFIER_VERSION):
        self.__key = secrets.token_bytes(32)  # process-local, never serialized or exposed
        self.version = version

    def _seal(self, cert: Certificate) -> str:
        return hmac.new(self.__key, cert.payload().encode(), hashlib.sha256).hexdigest()

    def issue(self, **bound) -> Certificate:
        cert = Certificate(verifier_version=self.version, **bound)
        return replace(cert, seal=self._seal(cert))

    def authentic(self, cert) -> bool:
        return (type(cert) is Certificate and cert.verifier_version == self.version
                and isinstance(cert.seal, str) and hmac.compare_digest(cert.seal, self._seal(cert)))

    @staticmethod
    def mismatched(cert: Certificate, expected: dict) -> tuple:
        """Names of bound fields whose presented value differs from the re-derived value."""
        return tuple(k for k, v in expected.items() if getattr(cert, k) != v)
