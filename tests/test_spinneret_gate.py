from __future__ import annotations

import unittest

from pan_cryst_align.spinneret_gate.contracts import GatePolicy
from pan_cryst_align.spinneret_gate.service import SpinneretGateService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


def _smp(sid: str, spn: str, ts: int, vals: tuple[float, ...], y: float, tag: str = "standard", pad: bool = False) -> TowSample:
    names = ("steam_temp_c", "steam_pressure_kpa", "draw_ratio", "residence_sec", "tow_denier", "moisture_pct")
    return TowSample(sid, "line-A", "zone-steam-hp", spn, ts, dict(zip(names, vals)), y, 1.0, pad, tag)


def _build_norm_batch(extra_samples: list[TowSample], batch_size: int = 64) -> tuple:
    base = [
        _smp(f"std-{i:02d}", f"spn-0{(i % 3) + 1}", 1000 + i * 10,
             (170.0 + (i % 4) * 1.5, 300.0 + (i % 4) * 5.0, 4.8 + (i % 3) * 0.15,
              28.0 + (i % 4) * 0.8, 1.55 + (i % 3) * 0.04, 8.5 + (i % 3) * 0.2),
             54.0 + (i % 4) * 0.7)
        for i in range(18)
    ]
    masked = TowIntakeService().ingest(base + extra_samples, batch_size=batch_size).all_records()
    return SteamNormService().fit_transform(masked, NormRuleSpec(rule_version="steam-v1")).records


class TestSpinneretGateService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SpinneretGateService()
        self.policy = GatePolicy()

    def test_physical_bound_violation_rejected_with_zero_weight(self) -> None:
        bad = [
            _smp("bad-pressure", "spn-bad", 2000, (175.0, -25.0, 5.0, 28.0, 1.5, 8.5), 55.0),
            _smp("bad-cryst", "spn-bad", 2010, (175.0, 310.0, 5.0, 28.0, 1.5, 8.5), 99.5),
        ]
        res = self.svc.evaluate(_build_norm_batch(bad), self.policy)
        self.assertEqual(res.rejected_bounds_count, 2)
        self.assertEqual(res.weight_map["bad-pressure"], 0.0)
        self.assertEqual(res.weight_map["bad-cryst"], 0.0)
        self.assertIn("spn-bad", res.isolated_spinnerets)
        # Every reading of an isolated spinneret must carry an audit verdict.
        verdicts = {v.spinneret_id: v for v in res.isolation_verdicts}
        self.assertTrue(verdicts["spn-bad"].isolated)
        self.assertEqual(verdicts["spn-bad"].fault_readings, 2)

    def test_high_orientation_long_tail_regime_retained_not_clipped(self) -> None:
        high_orient = [
            _smp("ht-tagged", "spn-ht", 2100, (238.0, 680.0, 12.5, 42.0, 1.1, 4.2), 78.0, "high_orientation"),
            _smp("ht-inferred", "spn-ht", 2110, (232.0, 520.0, 10.2, 38.0, 1.2, 4.8), 74.0, "standard"),
        ]
        res = self.svc.evaluate(_build_norm_batch(high_orient), self.policy)
        self.assertEqual(res.long_tail_retained_count, 2)
        self.assertGreaterEqual(res.weight_map["ht-tagged"], self.policy.long_tail_min_weight)
        self.assertGreaterEqual(res.weight_map["ht-inferred"], self.policy.long_tail_min_weight)
        self.assertNotIn("spn-ht", res.isolated_spinnerets)

    def test_mislabeled_high_orientation_tag_on_drifting_head_does_not_bypass_gate(self) -> None:
        # Physically drifting readings that merely carry a high_orientation tag:
        # draw ratio and steam pressure are nowhere near the high-draw envelope.
        mislabeled = [
            _smp(f"fake-ht-{k}", "spn-fake", 2200 + k, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0), 41.0, "high_orientation")
            for k in range(2)
        ]
        res = self.svc.evaluate(_build_norm_batch(mislabeled), self.policy)
        self.assertEqual(res.long_tail_retained_count, 0)
        self.assertIn("spn-fake", res.isolated_spinnerets)
        for k in range(2):
            self.assertEqual(res.weight_map[f"fake-ht-{k}"], 0.0)
            decision = next(d for d in res.decisions if d.sample_id == f"fake-ht-{k}")
            self.assertEqual(decision.decision, "isolated_zeroed")

    def test_standard_outlier_spinneret_is_quarantined_and_all_readings_zeroed(self) -> None:
        outlier = [_smp(f"out-{k}", "spn-drift", 2200 + k, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0), 41.0) for k in range(2)]
        res = self.svc.evaluate(_build_norm_batch(outlier), self.policy)
        self.assertEqual(res.downweighted_count, 2)
        self.assertIn("spn-drift", res.isolated_spinnerets)
        # Quarantine forces zero weight on every reading of the bad head; no
        # attenuated-but-positive contribution may leak into the regression.
        for k in range(2):
            self.assertEqual(res.weight_map[f"out-{k}"], 0.0)
        self.assertEqual(res.isolated_zeroed_count, 2)

    def test_isolated_spinneret_residual_clean_readings_are_also_zeroed(self) -> None:
        mixed = [
            _smp("drift-out", "spn-mix", 2300, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0), 41.0),
            _smp("drift-ok", "spn-mix", 2310, (172.0, 305.0, 4.9, 28.5, 1.56, 8.6), 54.2),
        ]
        res = self.svc.evaluate(_build_norm_batch(mixed), self.policy)
        self.assertIn("spn-mix", res.isolated_spinnerets)
        self.assertEqual(res.weight_map["drift-out"], 0.0)
        # The otherwise clean residual reading must not keep polluting the
        # reconciliation once its spinneret is quarantined.
        self.assertEqual(res.weight_map["drift-ok"], 0.0)
        # Both readings carried positive pre-quarantine weight, so both are
        # forced to zero by the whole-head verdict.
        self.assertEqual(res.isolated_zeroed_count, 2)
        ok_decision = next(d for d in res.decisions if d.sample_id == "drift-ok")
        self.assertEqual(ok_decision.decision, "isolated_zeroed")

    def test_isolation_verdict_is_identical_under_micro_batch_and_whole_batch(self) -> None:
        bad = [
            _smp(f"out-{k}", "spn-drift", 2200 + k, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0), 41.0)
            for k in range(2)
        ]
        base = [
            _smp(f"std-{i:02d}", f"spn-0{(i % 3) + 1}", 1000 + i * 10,
                 (170.0 + (i % 4) * 1.5, 300.0 + (i % 4) * 5.0, 4.8 + (i % 3) * 0.15,
                  28.0 + (i % 4) * 0.8, 1.55 + (i % 3) * 0.04, 8.5 + (i % 3) * 0.2),
                 54.0 + (i % 4) * 0.7)
            for i in range(18)
        ]
        samples = base + bad
        # The gate is always evaluated over the full record set; emulate the
        # pipeline's batch-independent evaluation with two shard topologies.
        norm_whole = SteamNormService().fit_transform(
            TowIntakeService().ingest(samples, batch_size=64).all_records(),
            NormRuleSpec(rule_version="steam-v1"),
        )
        whole = self.svc.evaluate(norm_whole.records, self.policy)

        intake = TowIntakeService().ingest(samples, batch_size=7)
        norm_split = SteamNormService().fit_transform(intake.all_records(), NormRuleSpec(rule_version="steam-v1"))
        split = self.svc.evaluate(norm_split.records, self.policy)

        self.assertEqual(whole.isolated_spinnerets, split.isolated_spinnerets)
        self.assertEqual(whole.weight_map, split.weight_map)
        self.assertEqual(
            [(v.spinneret_id, v.fault_ratio, v.isolated) for v in whole.isolation_verdicts],
            [(v.spinneret_id, v.fault_ratio, v.isolated) for v in split.isolation_verdicts],
        )

    def test_scarce_high_orientation_spinneret_is_not_quarantined_from_single_reading(self) -> None:
        # A single high-draw reading from a rare long-tail head: evidence below
        # the minimum sample threshold must not trigger whole-head isolation.
        scarce = [_smp("scarce-1", "spn-rare", 2400, (235.0, 600.0, 11.5, 40.0, 1.15, 4.5), 76.0, "high_orientation")]
        res = self.svc.evaluate(_build_norm_batch(scarce), self.policy)
        self.assertNotIn("spn-rare", res.isolated_spinnerets)
        self.assertGreaterEqual(res.weight_map["scarce-1"], self.policy.long_tail_min_weight)
        verdict = next(v for v in res.isolation_verdicts if v.spinneret_id == "spn-rare")
        self.assertFalse(verdict.isolated)
        self.assertIn("insufficient evidence", verdict.reason)

    def test_normal_envelope_samples_accepted_with_full_weight(self) -> None:
        res = self.svc.evaluate(_build_norm_batch([]), self.policy)
        self.assertEqual(res.accepted_count, 18)
        self.assertEqual(res.downweighted_count, 0)
        self.assertEqual(res.rejected_bounds_count, 0)
        self.assertEqual(res.isolated_spinnerets, ())

    def test_policy_loads_from_config_dict(self) -> None:
        pol = GatePolicy.from_config_dict({
            "steam_temp_c": {"min": 100.0, "max": 250.0}, "crystallinity_pct": {"min": 20.0, "max": 90.0},
            "high_orientation_draw_min": 9.0, "outlier_mad_threshold": 4.0, "long_tail_min_weight": 0.88,
            "isolation_min_evidence": 3, "isolation_fault_ratio": 0.7,
        })
        self.assertEqual(pol.bounds.feature_limits["steam_temp_c"], (100.0, 250.0))
        self.assertEqual(pol.bounds.crystallinity_bounds, (20.0, 90.0))
        self.assertEqual(pol.high_orientation_draw_min, 9.0)
        self.assertEqual(pol.isolation_min_evidence, 3)
        self.assertEqual(pol.isolation_fault_ratio, 0.7)

    def test_inactive_records_receive_zero_weight_without_decision_entry(self) -> None:
        pad = _smp("PAD_GATE", "spn-01", 2500, (170.0, 300.0, 4.8, 28.0, 1.5, 8.5), 55.0, pad=True)
        res = self.svc.evaluate(_build_norm_batch([pad]), self.policy)
        self.assertEqual(res.weight_map["PAD_GATE"], 0.0)
        self.assertEqual(len(res.decisions), 18)


if __name__ == "__main__":
    unittest.main()
