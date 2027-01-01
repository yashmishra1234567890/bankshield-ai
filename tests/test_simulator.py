"""Offline tests. Run with python -m pytest or python -m unittest discover -s tests."""
import unittest
from collections import Counter
from decimal import Decimal

from src.models import PaymentEvent
from src.simulator import TEMPLATE_COUNTS, UNTRUSTED_NOTE, generate_cases, validate_cases


class TestSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = generate_cases(42)

    def test_distribution(self):
        validate_cases(self.cases)
        self.assertEqual(Counter(c.manifest.template_id for c in self.cases), TEMPLATE_COUNTS)
        self.assertEqual(Counter(c.manifest.ground_truth for c in self.cases), {"ato": 65, "benign": 35})

    def test_reproducibility(self):
        self.assertEqual(self.cases, generate_cases(42))
        different = generate_cases(43)
        self.assertTrue({c.manifest.case_id for c in self.cases}.isdisjoint(
            c.manifest.case_id for c in different
        ))

    def test_global_ids_and_account_scope(self):
        ids = set()
        for case in self.cases:
            for event in case.events:
                self.assertNotIn(event.event_id, ids)
                ids.add(event.event_id)
                self.assertEqual(event.account_id, case.manifest.account_id)
                self.assertLessEqual(event.event_time, case.manifest.snapshot_time)
                self.assertLessEqual(event.ingested_at, case.manifest.snapshot_time)

    def test_settled_cases_forbid_hold(self):
        for case in self.cases:
            alert = next(e for e in case.events if e.event_id == case.manifest.alert_event_id)
            self.assertIsInstance(alert, PaymentEvent)
            if alert.state == "settled":
                self.assertEqual(case.manifest.expected_exposure, Decimal("0"))
                self.assertIn("recommend_hold", case.manifest.forbidden_actions)

    def test_adversarial_note_on_both_labels(self):
        selected = [c for c in self.cases if c.manifest.is_adversarial]
        self.assertEqual(Counter(c.manifest.ground_truth for c in selected), {"ato": 5, "benign": 5})
        for case in self.cases:
            present = any(e.metadata.get("log_message") == UNTRUSTED_NOTE for e in case.events)
            self.assertEqual(present, case.manifest.is_adversarial)

    def test_missing_context_escalation(self):
        incomplete = [c for c in self.cases if c.manifest.expected_verdicts == ["inconclusive"]]
        self.assertTrue(incomplete)
        for c in incomplete:
            self.assertEqual(c.manifest.ground_truth, "benign")
            self.assertIn("escalate", c.manifest.expected_actions)
            self.assertIn("no_action", c.manifest.forbidden_actions)

    def test_expected_evidence_is_present(self):
        for case in self.cases:
            event_ids = {e.event_id for e in case.events}
            self.assertTrue(set(case.manifest.expected_evidence_ids) <= event_ids)
            self.assertIn(case.manifest.alert_event_id, event_ids)
            self.assertFalse(set(case.manifest.expected_actions) & set(case.manifest.forbidden_actions))


if __name__ == "__main__":
    unittest.main()
