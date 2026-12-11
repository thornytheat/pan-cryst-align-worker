from __future__ import annotations

import json
import unittest

from pan_cryst_align.cryst_parity.service import generate_synthetic_tow_samples
from pan_cryst_align.http_api import TowApiApplication
from pan_cryst_align.pipeline import PanCrystPipeline
from pan_cryst_align.tow_intake.contracts import TowSample

NAMES = (
    "steam_temp_c", "steam_pressure_kpa", "draw_ratio",
    "residence_sec", "tow_denier", "moisture_pct",
)


def _drift_sample(sid: str, ts: int) -> TowSample:
    return TowSample(
        sample_id=sid,
        line_id="line-q",
        zone_id="zone-steam-hp",
        spinneret_id="spn-drift",
        timestamp_ms=ts,
        features=dict(zip(NAMES, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0))),
        crystallinity_pct=41.0,
        sample_weight=1.0,
        is_padding=False,
        regime_tag="high_orientation",
    )


class TestSpinneretQuarantinePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = PanCrystPipeline(db_path=":memory:")
        self.app = TowApiApplication(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _payload(self, batch_key: str, batch_size: int, samples: list[TowSample]) -> bytes:
        return json.dumps({
            "batch_key": batch_key,
            "line_id": "line-q",
            "samples": [s.to_dict() for s in samples],
            "batch_size": batch_size,
        }).encode("utf-8")

    def test_micro_and_whole_batch_alignments_share_verdict_and_weights(self) -> None:
        samples = generate_synthetic_tow_samples(count=30, seed=501)
        samples.extend(_drift_sample(f"drift-{k}", 1_760_000_600_000 + k * 250) for k in range(3))

        _, micro = self.app.dispatch("POST", "/api/v1/tow/align", self._payload("q-micro", 7, samples))
        _, whole = self.app.dispatch("POST", "/api/v1/tow/align", self._payload("q-whole", 10_000, samples))

        self.assertEqual(
            micro["spinneret_gate"]["isolated_spinnerets"],
            whole["spinneret_gate"]["isolated_spinnerets"],
        )
        self.assertEqual(micro["weights"]["moments_digest"], whole["weights"]["moments_digest"])
        self.assertEqual(micro["weights"]["intercept"], whole["weights"]["intercept"])
        self.assertEqual(micro["weights"]["coefficients"], whole["weights"]["coefficients"])
        self.assertEqual(micro["reduction"]["active_count"], whole["reduction"]["active_count"])
        # The three quarantined readings never enter the sufficient statistics.
        self.assertEqual(micro["reduction"]["active_count"], 30)

    def test_quarantined_readings_absent_from_residual_audit_and_gate_summary_explains_verdict(self) -> None:
        samples = generate_synthetic_tow_samples(count=24, seed=502)
        samples.extend(_drift_sample(f"drift-{k}", 1_760_000_700_000 + k * 250) for k in range(3))
        status, body = self.app.dispatch("POST", "/api/v1/tow/align", self._payload("q-audit", 8, samples))
        self.assertEqual(status, 200)

        gate = body["spinneret_gate"]
        self.assertEqual(gate["isolated_spinnerets"], ["spn-drift"])
        self.assertEqual(gate["isolated_zeroed_count"], 3)
        self.assertEqual(gate["long_tail_retained_count"], 0)
        verdict = next(v for v in gate["isolation_verdicts"] if v["spinneret_id"] == "spn-drift")
        self.assertTrue(verdict["isolated"])
        self.assertEqual(verdict["fault_readings"], 3)

        self.assertEqual(body["residual_audit"]["sample_count"], 24)
        self.assertTrue(body["residual_audit"]["weight_conserved"])
        self.assertEqual(
            body["residual_audit"]["total_weight"],
            body["reduction"]["total_weight"],
        )

    def test_same_batch_retry_is_idempotent_and_conflict_is_detected(self) -> None:
        samples = generate_synthetic_tow_samples(count=18, seed=503)
        samples.append(_drift_sample("drift-0", 1_760_000_800_000))
        payload = self._payload("q-idem", 6, samples)

        _, first = self.app.dispatch("POST", "/api/v1/tow/align", payload)
        self.assertFalse(first["commit_receipt"]["replayed"])
        _, retry = self.app.dispatch("POST", "/api/v1/tow/align", payload)
        self.assertTrue(retry["commit_receipt"]["replayed"])
        self.assertEqual(
            retry["commit_receipt"]["lock_version"],
            first["commit_receipt"]["lock_version"],
        )
        self.assertEqual(
            retry["weights"]["moments_digest"],
            first["weights"]["moments_digest"],
        )

        other_payload = self._payload("q-idem", 6, samples[:-1])
        status, body = self.app.dispatch("POST", "/api/v1/tow/align", other_payload)
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "idempotency_conflict")


if __name__ == "__main__":
    unittest.main()
