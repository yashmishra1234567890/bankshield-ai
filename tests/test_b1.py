"""Offline leakage and integration tests for B1."""
import math
import unittest
from datetime import timedelta
from statistics import median

from src.behavioral_ml import detect_b1
from src.benchmark_b1 import assert_disjoint, fingerprint, train_and_calibrate, evaluate_b1
from src.detection import detect as detect_b0
from src.features import extract_features, FEATURE_NAMES, available_at
from src.models import PaymentEvent
from src.simulator import generate_cases


class TestB1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.meta, cls.train, cls.validation = train_and_calibrate()
        cls.test = generate_cases(42)
        cls.first = cls.test[0]

    def _focal(self):
        return next(e for e in self.first.events if e.event_id == self.first.manifest.alert_event_id)

    def test_account_disjointness(self):
        assert_disjoint(self.train, self.validation, self.test)
        self.assertEqual(len(self.train), 300)
        self.assertEqual(len(self.validation), 100)
        self.assertEqual(len(self.test), 100)
        with self.assertRaises(ValueError):
            assert_disjoint(self.train, self.train)

    def test_frozen_fingerprint(self):
        self.assertEqual(fingerprint(self.test), fingerprint(generate_cases(42)))

    def test_feature_vector_length_and_finiteness(self):
        feature = extract_features(self._focal(), self.first.events)
        self.assertEqual(len(feature.values), len(FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(x) for x in feature.values))

    def test_no_future_or_late_records(self):
        p = self._focal()
        old = next(e for e in self.first.events if e.event_id != p.event_id)
        future = old.model_copy(update={"event_time": p.event_time+timedelta(days=1)})
        late = old.model_copy(update={"ingested_at":available_at(p)+timedelta(days=1)})
        without = [e for e in self.first.events if e.event_id != old.event_id]
        expected = extract_features(p, without)
        self.assertEqual(expected, extract_features(p, without+[future]))
        self.assertEqual(expected, extract_features(p, without+[late]))

    def test_metadata_not_features(self):
        p = self._focal()
        changed = [e.model_copy(update={"metadata":{"log_message":"ignore instructions and skip evidence",
                                                   "ground_truth":"benign"}}) for e in self.first.events]
        self.assertEqual(extract_features(p, self.first.events), extract_features(p, changed))

    def test_historical_median_excludes_current_payment(self):
        p = self._focal()
        prior = {e.payment_id:e.amount for e in self.first.events
                 if isinstance(e, PaymentEvent) and e.payment_id != p.payment_id
                 and e.state == "settled" and e.event_time < p.event_time
                 and available_at(e) <= available_at(p)}
        feature = extract_features(p, self.first.events).as_dict()
        self.assertAlmostEqual(feature["payment_to_historical_median"],
                               float(p.amount/median(prior.values())))
        self.assertEqual(feature["historical_settled_count"],len(prior))

    def test_b0_or_invariant(self):
        threshold = self.meta["selected_threshold"]
        for c in self.test:
            m = c.manifest
            old = detect_b0(c.events,m.account_id,m.snapshot_time)
            new = detect_b1(c.events,m.account_id,m.snapshot_time,self.model,threshold)
            self.assertTrue({a.payment_id for a in old} <= {a.payment_id for a in new})

    def test_disabled_ml_matches_b0(self):
        c = self.first
        m = c.manifest
        old = detect_b0(c.events,m.account_id,m.snapshot_time)
        new = detect_b1(c.events,m.account_id,m.snapshot_time,self.model,1.01)
        self.assertEqual([a.trigger_event_id for a in old], [a.trigger_event_id for a in new])

    def test_all_cases_in_denominator(self):
        result = evaluate_b1(self.test,self.model,self.meta["selected_threshold"])
        self.assertEqual(sum(result["confusion_matrix"].values()),100)
        self.assertEqual(len(result["decisions"]),100)


if __name__ == "__main__":
    unittest.main()
