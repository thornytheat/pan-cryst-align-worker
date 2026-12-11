from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from pan_cryst_align.steam_norm.contracts import NormalizedRecord

from .contracts import (
    GateBatchResult,
    GatePolicy,
    RecordGateDecision,
    SpinneretIsolationVerdict,
)

MAD_CONSISTENCY = 1.4826
HIGH_ORIENT_TAGS: frozenset[str] = frozenset({"high_orientation", "high_draw", "ht_stretch"})
# Decision labels that constitute hard fault evidence for spinneret quarantine.
FAULT_DECISIONS: frozenset[str] = frozenset({"reject_bounds", "downweight"})


def _robust_channel_stats(records: Sequence[NormalizedRecord], dim: int) -> tuple[list[float], list[float]]:
    medians, scales = [], []
    for col in range(dim):
        vals = [r.norm_features[col] for r in records if col < len(r.valid_feature_mask) and r.valid_feature_mask[col]]
        if not vals:
            medians.append(0.0)
            scales.append(1.0)
            continue
        med = float(median(vals))
        devs = [abs(v - med) for v in vals]
        mad = float(median(devs))
        scale = mad * MAD_CONSISTENCY if mad > 1e-9 else max((sum(devs) / len(devs)) * 1.2533, 1.0)
        medians.append(med)
        scales.append(scale)
    return medians, scales


class SpinneretGateService:
    """Enforces physical steam bounds, isolates outlier spinnerets, preserves high-draw tails.

    The evaluation is a deterministic whole-batch procedure:
      1. physical bounds are checked and robust MAD scales are fitted once on
         every physically-valid reading of the batch;
      2. each reading is classified accept / downweight / retain_long_tail /
         reject_bounds, and a claimed high-orientation regime only grants
         long-tail protection when the process conditions corroborate the tag;
      3. spinneret-level quarantine verdicts are derived from the full-batch
         evidence, so micro-batch splits can never flip the isolation list;
      4. every reading of a quarantined spinneret is forced to zero weight,
         including otherwise clean-looking residual readings, so no isolated
         head participates in the reduction or the residual reconciliation.
    """

    def check_physical_bounds(self, record: NormalizedRecord, policy: GatePolicy) -> tuple[bool, list[str]]:
        bounds = policy.bounds
        violations: list[str] = []
        for col, fname in enumerate(policy.feature_names):
            if col >= len(record.raw_features) or not record.valid_feature_mask[col]:
                continue
            val = record.raw_features[col]
            limit = bounds.feature_limits.get(fname)
            if val is not None and math.isfinite(val) and limit is not None:
                if val < limit[0] or val > limit[1]:
                    violations.append(f"{fname}={val:.4g} outside [{limit[0]}, {limit[1]}]")
        if record.target_y is not None:
            lo_y, hi_y = bounds.crystallinity_bounds
            if record.target_y < lo_y or record.target_y > hi_y:
                violations.append(f"crystallinity_pct={record.target_y:.4g} outside [{lo_y}, {hi_y}]")
        return not violations, violations

    def is_high_orientation_regime(self, record: NormalizedRecord, policy: GatePolicy) -> bool:
        """True only when the high-orientation claim is backed by process data.

        Two corroborated paths grant long-tail protection:
          * an explicit high-orientation tag whose high-draw / high-pressure
            process envelope is actually met (a tag alone is never trusted, so
            a drifting head carrying a mislabeled tag falls back to ordinary
            outlier treatment);
          * no tag at all but the reading itself sits inside the high-draw /
            high-pressure envelope (the genuine inferred long tail).
        """
        idx_map = {n: i for i, n in enumerate(policy.feature_names)}
        di, pi = idx_map.get("draw_ratio"), idx_map.get("steam_pressure_kpa")
        if di is None or pi is None or not (record.valid_feature_mask[di] and record.valid_feature_mask[pi]):
            return False
        dv, pv = record.raw_features[di], record.raw_features[pi]
        if dv is None or pv is None or not (math.isfinite(dv) and math.isfinite(pv)):
            return False
        in_envelope = dv >= policy.high_orientation_draw_min and pv >= policy.high_orientation_pressure_min
        if not in_envelope:
            return False
        tag = record.regime_tag.strip().lower()
        if tag in HIGH_ORIENT_TAGS:
            return True
        return tag in ("", "standard", "normal")

    def _build_verdicts(
        self,
        per_spinneret: Mapping[str, list[str]],
        policy: GatePolicy,
    ) -> tuple[dict[str, SpinneretIsolationVerdict], frozenset[str]]:
        verdicts: dict[str, SpinneretIsolationVerdict] = {}
        isolated: set[str] = set()
        for spinneret_id in sorted(per_spinneret):
            labels = per_spinneret[spinneret_id]
            evaluated = len(labels)
            faults = sum(1 for label in labels if label in FAULT_DECISIONS)
            long_tail = sum(1 for label in labels if label == "retain_long_tail")
            ratio = faults / evaluated if evaluated else 0.0
            if evaluated < policy.isolation_min_evidence:
                quarantine, reason = False, (
                    f"insufficient evidence ({evaluated} < {policy.isolation_min_evidence}); scarce head protected"
                )
            elif ratio >= policy.isolation_fault_ratio:
                quarantine, reason = True, (
                    f"fault ratio {ratio:.2f} >= {policy.isolation_fault_ratio:.2f} across {evaluated} readings"
                )
            else:
                quarantine, reason = False, (
                    f"fault ratio {ratio:.2f} < {policy.isolation_fault_ratio:.2f}; long-tail readings preserved"
                )
            if quarantine:
                isolated.add(spinneret_id)
            verdicts[spinneret_id] = SpinneretIsolationVerdict(
                spinneret_id, evaluated, faults, long_tail, ratio, quarantine, reason,
            )
        return verdicts, frozenset(isolated)

    def evaluate(self, records: Sequence[NormalizedRecord], policy: GatePolicy | None = None) -> GateBatchResult:
        pol = policy or GatePolicy()
        dim = len(pol.feature_names)
        bounds_cache: dict[str, tuple[bool, list[str]]] = {}
        valid_for_stats: list[NormalizedRecord] = []
        for rec in records:
            if rec.active:
                ok, vio = self.check_physical_bounds(rec, pol)
                bounds_cache[rec.sample_id] = (ok, vio)
                if ok:
                    valid_for_stats.append(rec)

        medians, scales = _robust_channel_stats(valid_for_stats, dim)
        decisions: list[RecordGateDecision] = []
        weight_map: dict[str, float] = {}
        per_spinneret: dict[str, list[str]] = {}
        counts = {"accept": 0, "downweight": 0, "retain_long_tail": 0, "reject_bounds": 0}

        for rec in records:
            if not rec.active:
                weight_map[rec.sample_id] = 0.0
                continue
            ok, vio = bounds_cache[rec.sample_id]
            if not ok:
                counts["reject_bounds"] += 1
                weight_map[rec.sample_id] = 0.0
                per_spinneret.setdefault(rec.spinneret_id, []).append("reject_bounds")
                decisions.append(RecordGateDecision(
                    rec.sample_id, rec.spinneret_id, rec.zone_id, "reject_bounds",
                    rec.base_weight, 0.0, 0.0, "; ".join(vio),
                ))
                continue

            scores = [
                abs(rec.norm_features[c] - medians[c]) / scales[c]
                for c in range(dim) if c < len(rec.valid_feature_mask) and rec.valid_feature_mask[c]
            ]
            score = max(scores, default=0.0)
            if score > pol.outlier_mad_threshold:
                if self.is_high_orientation_regime(rec, pol):
                    ratio, decision, reason = max(pol.long_tail_min_weight, 0.90), "retain_long_tail", f"corroborated high-orientation retained ({score:.2f})"
                else:
                    ratio = max(pol.outlier_min_weight, 1.0 / (1.0 + score - pol.outlier_mad_threshold))
                    decision, reason = "downweight", f"outlier attenuated ({score:.2f})"
            else:
                ratio, decision, reason = 1.0, "accept", "within_envelope"

            counts[decision] += 1
            gated_w = rec.base_weight * ratio
            weight_map[rec.sample_id] = gated_w
            per_spinneret.setdefault(rec.spinneret_id, []).append(decision)
            decisions.append(RecordGateDecision(
                rec.sample_id, rec.spinneret_id, rec.zone_id, decision,
                rec.base_weight, gated_w, round(score, 6), reason,
            ))

        # Whole-batch spinneret quarantine: deterministic and independent of
        # any micro-batch boundary because it is computed over every reading.
        verdicts, isolated = self._build_verdicts(per_spinneret, pol)

        zeroed = 0
        if isolated:
            finalized: list[RecordGateDecision] = []
            for dec in decisions:
                if dec.spinneret_id in isolated and dec.gated_weight > 0.0:
                    zeroed += 1
                    weight_map[dec.sample_id] = 0.0
                    finalized.append(RecordGateDecision(
                        dec.sample_id, dec.spinneret_id, dec.zone_id, "isolated_zeroed",
                        dec.original_weight, 0.0, dec.robust_score,
                        f"{dec.reason}; spinneret quarantined from full-batch evidence",
                    ))
                else:
                    finalized.append(dec)
            decisions = finalized

        return GateBatchResult(
            tuple(decisions), weight_map, counts["accept"], counts["downweight"],
            counts["retain_long_tail"], counts["reject_bounds"], tuple(sorted(isolated)),
            tuple(verdicts[s] for s in sorted(verdicts)), zeroed,
        )
