"""BN-C18: neural scores are not statistical evidence; the shadow contract is read-only (R9E).

These tests need neither torch nor the Tower. A duck-typed fake Session raises if the contract
calls any Session method or reads ``session.query``; the real Tower is exercised by
``test_bn_c17_c19_tower_parity.py``.
"""
import copy
import hashlib
import unittest
from fractions import Fraction as F

from ralph.bunnynet import (BunnyNet, CoverageSpec, Disposition as D, EvidenceBlock, INDEPENDENT_BLOCKS,
                            KNOWN_COVARIANCE, LINEAR_MODEL, ZERO_MEAN_NOISE, AddEvidence, AddPartition, RevokeSource,
                            AdmissionQuery)
from ralph.bunnynet.contracts import BOUNDED_SYSTEMATIC_PERTURBATION, NO_SYSTEMATIC_PERTURBATION, BiasModel
from ralph.bunnynet.exact import SpecificationError
from ralph.bunnynet.provenance import BlockProvenance
from ralph.integration.tower_contract import (MAX_DEPTH, NEURAL_SCORE_STATUS, ContractViolation, StepRecord,
                                              TraceRecord, clock_of, copy_trace, plain)
from ralph.integration.tower_shadow import (CALIBRATED_BY_DECLARATION, UNCERTIFIED_EVIDENCE, NeuralScoreRefused,
                                            ScoreCalibration, ShadowObserver, score_evidence)


class FakeTensor:
    def __init__(self, data, dtype="float32"):
        self.data = data
        self.dtype = dtype

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return copy.deepcopy(self.data)


class Raw:
    def __init__(self, position, oldest):
        self.position = position
        self.oldest = oldest


class Recurrent:
    def __init__(self, position):
        self.position = position


def _forbidden(name):
    def method(self, *args, **kwargs):
        raise AssertionError(f"the shadow contract called Session.{name}")
    return method


SESSION_METHODS = ("check", "select", "consume", "ingest", "seal_archive", "scroll_archive", "close", "typed_commit",
                   "plan_admission", "validate", "_interpret", "_predict", "_stamp", "_encode", "_publish")


class FakeSession:
    """Shaped like runtime/session.py; every Session method and session.query are traps."""

    def __init__(self, support=(0.25, -1.5)):
        self.closed = False
        self._in_cycle = False
        self.raw = Raw(100, 0)
        self.s = Recurrent(68)
        self.evidence_end = 96
        self.roles = [(0, 96, "HISTORY"), (96, 100, "USER")]
        self.pred = 65
        self.rev = (False, ("w", 1, 2, 0, "float32", "cpu", (2, 2), True))
        self.support = FakeTensor([list(support)])
        self.trace = dict(path=(0, 32), termination="HOP_BUDGET", proof_status="UNVERIFIED",
                          commitment=dict(status="UNSUPPORTED_TYPED_GEOMETRY", emission=None),
                          steps=[dict(selected=0, candidate_ids=FakeTensor([0, 32, 64], "int64"),
                                      support_logits=FakeTensor([0.5, 0.5]), stop_logits=FakeTensor([1.0, -1.0]),
                                      span_weights=FakeTensor([0.0] * 33)),
                                 dict(selected=32, candidate_ids=FakeTensor([32, 64], "int64"),
                                      support_logits=self.support, stop_logits=FakeTensor([2.0, -2.0]),
                                      span_weights=FakeTensor([0.0] * 33))])

    @property
    def query(self):
        raise AssertionError("the shadow contract read session.query (reuse authority)")


for _name in SESSION_METHODS:
    setattr(FakeSession, _name, _forbidden(_name))


class MovingClockSession(FakeSession):
    """The raw clock advances on every read: an observation must be refused."""

    @property
    def raw(self):
        self._raw.position += 1
        return self._raw

    @raw.setter
    def raw(self, value):
        self._raw = value


def bunnynet_with(block, prov):
    # CLEAN blocks need NO_SYSTEMATIC_PERTURBATION, bias-bounded blocks BOUNDED_SYSTEMATIC_PERTURBATION.
    bn = BunnyNet(2, assumptions=(LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS,
                                  BOUNDED_SYSTEMATIC_PERTURBATION, NO_SYSTEMATIC_PERTURBATION))
    assert bn.apply(AddPartition("tower")).disposition is D.COMMITTED
    assert bn.apply(AddPartition("lab")).disposition is D.COMMITTED
    # A clean laboratory reading of the second coordinate, so the target (1, 0) is the only open question.
    out = bn.apply(AddEvidence("lab", EvidenceBlock("lab0", "lab", ((0, 1),), ((1,),), (3,)), BlockProvenance(clean=True)))
    assert out.disposition is D.COMMITTED
    out = bn.apply(AddEvidence("tower", block, prov))
    return bn, out


def calibration(**kw):
    base = dict(source="tower:support", design_row=(1, 0), variance=F(1, 4),
                bias=BiasModel(((1,),), F(1, 2), "declared drift bound of the score (synthetic test)"),
                justification="synthetic test declaration; no calibration data exist", field="support_logits",
                step=-1, component=0, scale=2, offset=F(1, 3))
    base.update(kw)
    return ScoreCalibration(**base)


class ContractTests(unittest.TestCase):
    def test_copy_is_plain_marked_and_holds_no_references(self):
        s = FakeSession()
        rec = copy_trace(s)
        self.assertIsInstance(rec, TraceRecord)
        self.assertEqual(rec.path, (0, 32))
        self.assertEqual(rec.steps[1], StepRecord(32, (32, 64), ((0.25, -1.5),), (2.0, -2.0)))
        self.assertTrue(all(step.score_status == NEURAL_SCORE_STATUS for step in rec.steps))
        self.assertEqual(rec.commitment, (("emission", None), ("status", "UNSUPPORTED_TYPED_GEOMETRY")))
        self.assertEqual(rec.clock, clock_of(s))
        before = rec.canonical()
        s.support.data[0][0] = 99.0  # later in-place change of the Tower tensor
        s.trace["path"] = (64,)
        self.assertEqual(rec.canonical(), before)

    def test_unknown_objects_are_named_not_kept_and_depth_is_bounded(self):
        marker = object()
        self.assertEqual(plain({"b": [1, 2], "a": marker}), (("a", "<object>"), ("b", (1, 2))))
        deep = 0
        for _ in range(MAX_DEPTH + 2):
            deep = [deep]
        with self.assertRaises(ContractViolation):
            plain(deep)

    def test_refusals_closed_inside_cycle_and_invalidated(self):
        s = FakeSession()
        s._in_cycle = True
        with self.assertRaisesRegex(ContractViolation, "inside a Session cycle"):
            copy_trace(s)
        s._in_cycle = False
        s.trace = None
        with self.assertRaisesRegex(ContractViolation, "no trace"):
            copy_trace(s)
        s.closed = True
        with self.assertRaisesRegex(ContractViolation, "closed"):
            copy_trace(s)

    def test_model_binding_changes_with_the_revision(self):
        a, b = FakeSession(), FakeSession()
        b.rev = (False, ("w", 1, 2, 1, "float32", "cpu", (2, 2), True))  # version counter advanced
        self.assertEqual(copy_trace(a).model_binding, copy_trace(FakeSession()).model_binding)
        self.assertNotEqual(copy_trace(a).model_binding, copy_trace(b).model_binding)


class ObserverTests(unittest.TestCase):
    def test_observer_reads_without_calling_methods(self):
        obs = ShadowObserver(limit=4)
        rec = obs.observe(FakeSession(), "cycle")
        self.assertEqual(obs.summary()["observed"], 1)
        self.assertEqual(obs.summary()["score_status"], [NEURAL_SCORE_STATUS])
        self.assertEqual(obs.nbytes(), rec.nbytes())

    def test_a_moving_clock_is_refused(self):
        with self.assertRaisesRegex(ContractViolation, "clock moved"):
            ShadowObserver().observe(MovingClockSession())

    def test_memory_is_bounded(self):
        obs = ShadowObserver(limit=3)
        sizes = [obs.observe(FakeSession(support=(i / 7, -i)), str(i)).nbytes() for i in range(10)]
        summary = obs.summary()
        self.assertEqual((summary["observed"], summary["retained"], summary["dropped"]), (10, 3, 7))
        self.assertEqual(obs.labels, ["7", "8", "9"])
        self.assertLessEqual(obs.nbytes(), 3 * max(sizes))
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(SpecificationError):
                ShadowObserver(limit=bad)


class NeuralScoreTests(unittest.TestCase):
    def setUp(self):
        self.record = copy_trace(FakeSession())

    def test_a_score_without_calibration_is_refused(self):
        with self.assertRaises(NeuralScoreRefused) as ctx:
            score_evidence(self.record, None, block_id="tower:0")
        self.assertEqual(ctx.exception.status, UNCERTIFIED_EVIDENCE)
        self.assertIn(NEURAL_SCORE_STATUS, str(ctx.exception))
        with self.assertRaises(SpecificationError):
            score_evidence({"support_logits": 0.25}, calibration(), block_id="tower:0")

    def test_a_calibration_needs_bias_justification_and_valid_fields(self):
        bad = [dict(bias=None), dict(justification=" "), dict(variance=0), dict(variance=0.25),
               dict(field="span_weights"), dict(scale=0), dict(design_row=()), dict(source=""),
               dict(bias=BiasModel(((1,), (1,)), 1, "two rows"))]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(SpecificationError):
                calibration(**kw)
        with self.assertRaises(SpecificationError):
            BiasModel(((1,),), 1, "")
        with self.assertRaises(SpecificationError):  # no such score
            score_evidence(self.record, calibration(component=5), block_id="tower:0")

    def test_a_calibrated_score_is_an_exact_declared_block(self):
        block, prov, status = score_evidence(self.record, calibration(), block_id="tower:0")
        self.assertEqual(status, CALIBRATED_BY_DECLARATION)
        self.assertEqual(block.observations, (2 * F(0.25) + F(1, 3),))  # exact: 5/6
        self.assertEqual(block.observations, (F(5, 6),))
        self.assertEqual((block.source_id, block.design, block.covariance),
                         ("neural:tower:support", ((1, 0),), ((F(1, 4),),)))
        self.assertFalse(prov.clean)
        self.assertEqual(prov.bias.radius, F(1, 2))
        # A score that is not exactly representable keeps its exact binary value; nothing is rounded.
        rec = copy_trace(FakeSession(support=(0.1, 0.0)))
        block, _, _ = score_evidence(rec, calibration(scale=1, offset=0), block_id="tower:1")
        self.assertEqual(block.observations, (F(0.1),))
        self.assertNotEqual(block.observations, (F(1, 10),))

    def test_the_declared_bias_enters_the_admission_radius(self):
        block, prov, _ = score_evidence(self.record, calibration(), block_id="tower:0")
        bn, out = bunnynet_with(block, prov)
        self.assertIs(out.disposition, D.COMMITTED)
        query = AdmissionQuery("identity", (1, 0), 3, CoverageSpec("CHEBYSHEV", F(1, 4)))
        rep = bn.assess(query)
        # The same numbers declared CLEAN (only possible by bypassing the adapter) give a smaller radius.
        clean_bn, _ = bunnynet_with(block, BlockProvenance(clean=True))
        clean = clean_bn.assess(query)
        self.assertEqual(rep.estimate, clean.estimate)
        self.assertEqual(rep.variance, clean.variance)
        # Chebyshev k = 2, V = 1/4: variance part 1; the declared bias adds exactly its radius 1/2.
        self.assertEqual((clean.radius_upper, clean.bias_rational), (1, 0))
        self.assertEqual((rep.radius_lower, rep.radius_upper, rep.bias_rational), (F(3, 2), F(3, 2), F(1, 2)))


    def test_pseudo_calibrations_are_refused(self):
        # A flag, a status string, a digest of the score, a provenance or a bias model is not a calibration.
        digest = hashlib.sha256(repr(self.record.steps[-1].support_logits).encode()).hexdigest()
        for fake in (True, 1, "CALIBRATED", "VERIFIED_EXPLICIT", {"verified": True, "variance": 1}, digest,
                     BlockProvenance(clean=True), BiasModel(((1,),), 0, "zero bias asserted")):
            with self.subTest(fake=type(fake).__name__), self.assertRaises(NeuralScoreRefused) as ctx:
                score_evidence(self.record, fake, block_id="tower:0")
            self.assertEqual(ctx.exception.status, UNCERTIFIED_EVIDENCE)
        with self.assertRaises(TypeError):  # no Boolean certification field exists
            calibration(verified=True)

    def test_model_confidence_as_purported_evidence_admits_a_false_claim_and_is_revocable(self):
        # The stop head's confidence logit offered as a calibrated reading of xi_1, with an overconfident
        # declaration (variance 1/100, bias radius 1/100). The world has xi_1 = 0. The adapter accepts the
        # declaration (it is explicit and justified), BunnyNet admits under it, and the admitted claim is false:
        # BunnyNet's guarantee is conditional on the calibration, which RALPH does not check against data.
        rec = copy_trace(FakeSession())
        self.assertEqual(rec.steps[-1].stop_logits, (2.0, -2.0))
        cal = calibration(source="tower:stop-confidence", field="stop_logits", component=0, scale=1, offset=0,
                          variance=F(1, 100), bias=BiasModel(((1,),), F(1, 100), "overconfident declaration (test)"))
        block, prov, status = score_evidence(rec, cal, block_id="tower:conf")
        self.assertEqual(status, CALIBRATED_BY_DECLARATION)
        self.assertEqual(block.observations, (F(2.0),))  # the logit itself, as declared by the selector
        bn, out = bunnynet_with(block, prov)
        query = AdmissionQuery("identity", (1, 0), F(1, 2), CoverageSpec("CHEBYSHEV", F(1, 4)))
        rep = bn.assess(query)
        self.assertIs(rep.disposition, D.ADMITTED)
        truth = 0
        self.assertGreater(abs(rep.estimate - truth), rep.radius_upper)  # admitted and false
        # Neural-derived evidence stays revocable by its source; without it xi_1 is not identifiable.
        self.assertIs(bn.apply(RevokeSource("neural:tower:stop-confidence")).disposition, D.COMMITTED)
        self.assertIs(bn.assess(query).disposition, D.NONIDENTIFIABLE_CERTIFIED)


if __name__ == "__main__":
    unittest.main()
