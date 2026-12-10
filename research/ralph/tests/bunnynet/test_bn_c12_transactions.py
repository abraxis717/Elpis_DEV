"""BN-C12: transaction integrity.

Commit installs a state only after (1) the certificate is authentic for this verifier,
(2) it is bound to the live prior state, and (3) re-running the governors on the live state
re-derives exactly the same certificate. Forged, edited, foreign, stale and mismatched
certificates are refused with a typed disposition, the failed obligation is logged, the
state is untouched, and a retry against the new state is possible.
"""
import unittest
from dataclasses import replace
from fractions import Fraction as F

from bn_fixtures import FULL_ASSUMPTIONS, eye
from ralph.bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, Certificate,
                            CoverageSpec, EvidenceBlock, MergePartitions, Proposal, RevokeSource)
from ralph.bunnynet.contracts import Disposition as D, Outcome

CHEB = CoverageSpec("CHEBYSHEV", F(1, 4))


def net():
    bn = BunnyNet(2, assumptions=FULL_ASSUMPTIONS)
    bn.apply(AddPartition("p"))
    bn.apply(AddPartition("q"))
    bn.apply(AddEvidence("p", EvidenceBlock("b0", "s0", eye(2), eye(2), (F(1), F(2))), BlockProvenance(clean=True)))
    return bn


def evidence(i, z):
    return AddEvidence("q", EvidenceBlock(i, "s1", ((1, 1),), ((1,),), (F(z),)), BlockProvenance(clean=True))


class Certificates(unittest.TestCase):
    def test_happy_path_and_epoch(self):
        bn = net()
        prop = bn.propose(evidence("b1", 3))
        self.assertIs(prop.outcome.disposition, D.FEASIBLE_CERTIFIED)
        out = bn.commit(prop)
        self.assertIs(out.disposition, D.COMMITTED)
        self.assertEqual(bn.state.digest(), prop.certificate.proposed_digest)
        self.assertEqual(bn.state.epoch, 4)

    def test_edited_certificate_is_refused(self):
        bn = net()
        prop = bn.propose(evidence("b1", 3))
        before = bn.state.digest()
        for field, value in (("disposition", D.COMMITTED), ("obligations", ()), ("assumptions", ()),
                             ("proposed_digest", "0" * 64), ("kind", "TRANSITION:RevokeSource")):
            forged = replace(prop.certificate, **{field: value})
            out = bn.commit(replace(prop, certificate=forged))
            self.assertIs(out.disposition, D.REJECTED_CERTIFICATE, field)
            self.assertEqual(bn.state.digest(), before)

    def test_caller_built_certificate_with_copied_seal_is_refused(self):
        bn = net()
        prop = bn.propose(evidence("b1", 3))
        c = prop.certificate
        fake = Certificate(c.kind, c.disposition, c.prior_digest, c.proposed_digest, c.subject_digest,
                           c.estimator_digest, c.provenance_digest, c.assumptions, c.policy_digest,
                           c.verifier_version, c.obligations + (("verified", True),), c.seal)
        self.assertIs(bn.commit(replace(prop, certificate=fake)).disposition, D.REJECTED_CERTIFICATE)
        self.assertIs(bn.commit(replace(prop, certificate=replace(c, seal=""))).disposition, D.REJECTED_CERTIFICATE)
        self.assertIs(bn.commit("verified").disposition, D.REJECTED_CERTIFICATE)
        self.assertIs(bn.commit(Proposal(prop.transition, Outcome(D.FEASIBLE_CERTIFIED), None)).disposition,
                      D.REJECTED_CERTIFICATE)

    def test_certificate_from_another_instance_is_refused(self):
        a, b = net(), net()
        self.assertEqual(a.state.digest(), b.state.digest())  # identical states, different verifiers
        prop = a.propose(evidence("b1", 3))
        out = b.commit(prop)
        self.assertIs(out.disposition, D.REJECTED_CERTIFICATE)
        self.assertIn("not issued by this verifier", out.obligation)

    def test_certificate_for_another_transition_is_refused(self):
        bn = net()
        prop = bn.propose(evidence("b1", 3))
        swapped = replace(prop, transition=evidence("b1", 4))  # same shape, different observation
        out = bn.commit(swapped)
        self.assertIs(out.disposition, D.REJECTED_CERTIFICATE)
        self.assertIn("subject_digest", out.obligation)

    def test_tampered_preview_is_never_installed(self):
        bn = net()
        prop = bn.propose(evidence("b1", 3))
        other = bn.propose(evidence("b1", 99)).preview
        out = bn.commit(replace(prop, preview=other))
        self.assertIs(out.disposition, D.COMMITTED)
        self.assertEqual(bn.state.digest(), prop.certificate.proposed_digest)  # re-derived, not the preview

    def test_stale_certificate_and_retry(self):
        bn = net()
        first = bn.propose(evidence("b1", 3))
        second = bn.propose(evidence("b2", 5))
        self.assertIs(bn.commit(first).disposition, D.COMMITTED)
        stale = bn.commit(second)
        self.assertIs(stale.disposition, D.REJECTED_STALE)
        self.assertIs(bn.commit(first).disposition, D.REJECTED_STALE)  # no replay either
        retry = bn.propose(second.transition)  # re-proposed against the new live state
        self.assertIs(bn.commit(retry).disposition, D.COMMITTED)


class AtomicFailure(unittest.TestCase):
    def test_failed_transitions_leave_state_unchanged_and_are_logged(self):
        bn = net()
        cases = [
            (AddPartition("p"), D.REJECTED_STRUCTURAL),
            (AddEvidence("zz", EvidenceBlock("x", "s9", ((1, 0),), ((1,),), (F(1),)), BlockProvenance(clean=True)),
             D.REJECTED_STRUCTURAL),
            (AddEvidence("q", EvidenceBlock("b0", "s9", ((1, 0),), ((1,),), (F(1),)), BlockProvenance(clean=True)),
             D.REJECTED_STRUCTURAL),
            (AddEvidence("q", EvidenceBlock("x", "s0", ((1, 0),), ((1,),), (F(1),)), BlockProvenance(clean=True)),
             D.REJECTED_STRUCTURAL),
            (AddEvidence("q", EvidenceBlock("x", "s9", ((1, 0, 0),), ((1,),), (F(1),)), BlockProvenance(clean=True)),
             D.INVALID_SPECIFICATION),
            (AddEvidence("q", EvidenceBlock("x", "s9", ((1, 0),), ((1,),), (F(1),), (("b0", ((0, 0),)),)),
                         BlockProvenance(clean=True)), D.UNSUPPORTED_CORRELATION),
            (MergePartitions("p", "p", "m"), D.REJECTED_STRUCTURAL),
            (RevokeSource("nobody"), D.REJECTED_STRUCTURAL),
            ("not a transition", D.INVALID_SPECIFICATION),
        ]
        for t, expected in cases:
            before = bn.state.digest()
            out = bn.apply(t)
            self.assertIs(out.disposition, expected, t)
            self.assertTrue(out.obligation)
            self.assertEqual(bn.state.digest(), before)
            self.assertEqual(bn.audit_log()[-1][2:], (expected.value, out.obligation))

    def test_correlation_with_unretained_evidence_is_refused_atomically(self):
        bn = net()
        bn.apply(evidence("b1", 3))  # partition q does not retain raw evidence
        before = bn.state.digest()
        corr = AddEvidence("q", EvidenceBlock("b2", "s1", ((1, 1),), ((1,),), (F(2),), (("b1", ((F(1, 2),),)),)),
                           BlockProvenance(clean=True))
        out = bn.apply(corr)
        self.assertIs(out.disposition, D.UNSUPPORTED_CORRELATION)
        self.assertEqual(bn.state.digest(), before)

    def test_assumption_tokens_are_enforced(self):
        bn = BunnyNet(1)  # base assumptions only: no INDEPENDENT_BLOCKS, no perturbation declarations
        bn.apply(AddPartition("p"))
        out = bn.apply(AddEvidence("p", EvidenceBlock("x", "s", ((1,),), ((1,),), (F(1),)), BlockProvenance(clean=True)))
        self.assertIs(out.disposition, D.UNSUPPORTED_ASSUMPTION)


class AnswerCommitment(unittest.TestCase):
    def test_answer_requires_live_reverified_admission(self):
        bn = net()
        q = AdmissionQuery("identity", (1, 0), F(10), CHEB)
        rep, cert = bn.admit(q)
        self.assertIs(rep.disposition, D.ADMITTED)
        self.assertIs(bn.commit_answer(q, cert).disposition, D.COMMITTED)
        other_q = AdmissionQuery("identity", (0, 1), F(10), CHEB)
        self.assertIs(bn.commit_answer(other_q, cert).disposition, D.REJECTED_CERTIFICATE)
        self.assertIs(bn.commit_answer(q, replace(cert, obligations=())).disposition, D.REJECTED_CERTIFICATE)
        bn.apply(evidence("b1", 3))
        self.assertIs(bn.commit_answer(q, cert).disposition, D.REJECTED_STALE)
        prop_cert = bn.propose(evidence("b9", 1)).certificate  # a transition certificate is not an admission
        self.assertIs(bn.commit_answer(q, prop_cert).disposition, D.REJECTED_CERTIFICATE)

    def test_no_certificate_for_unadmitted_inference(self):
        bn = net()
        rep, cert = bn.admit(AdmissionQuery("identity", (1, 0), F(1, 100), CHEB))
        self.assertIs(rep.disposition, D.NOT_ADMITTED)
        self.assertIsNone(cert)
        self.assertIs(bn.commit_answer(AdmissionQuery("identity", (1, 0), F(1, 100), CHEB), cert).disposition,
                      D.REJECTED_CERTIFICATE)


if __name__ == "__main__":
    unittest.main()
