"""
Custom Clinical Metrics Extending RAGAS Patterns

Defines domain-specific evaluation metrics for clinical RAG pipelines
that go beyond the standard RAGAS metrics (faithfulness, relevancy,
precision, recall).

Custom metrics:
    1. Clinical Citation Accuracy — are clinical guidelines correctly cited?
    2. Medication Safety — are medication recommendations safe?
    3. Guideline Adherence — does the answer follow clinical guidelines?
    4. Temporal Accuracy — are time-sensitive recommendations current?
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CustomMetricResult:
    """Result of a custom metric evaluation."""
    metric_name: str
    score: float  # 0.0 - 1.0
    severity: str = "info"  # "info", "warning", "critical"
    findings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


@dataclass
class ClinicalRAGSample:
    """Extended RAG sample with clinical-specific metadata."""
    sample_id: str
    question: str
    answer: str
    contexts: list[str]
    ground_truth: Optional[str] = None
    patient_medications: list[str] = field(default_factory=list)
    patient_allergies: list[str] = field(default_factory=list)
    patient_conditions: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metric 1: Clinical Citation Accuracy
# ---------------------------------------------------------------------------

class ClinicalCitationAccuracy:
    """
    Evaluates whether clinical claims in the answer are properly
    attributable to specific retrieved context chunks.

    In clinical settings, it is not enough for an answer to be faithful
    to the context in aggregate. Each specific clinical recommendation
    should be traceable to a specific guideline or source.
    """

    def evaluate(self, sample: ClinicalRAGSample) -> CustomMetricResult:
        """Score how well clinical claims map to specific context sources."""

        # Extract clinical claims (medication dosages, thresholds, recommendations)
        clinical_patterns = [
            r"\d+\s*(?:mg|ml|mcg|units?)\b",  # Dosages
            r"(?:every|q)\s*\d+\s*(?:hours?|h|days?|d)\b",  # Frequencies
            r"(?:>|<|>=|<=|above|below)\s*\d+",  # Thresholds
            r"(?:should|must|recommend|consider|avoid)\s+\w+",  # Recommendations
        ]

        answer_lower = sample.answer.lower()
        clinical_claims = []
        for pattern in clinical_patterns:
            matches = re.findall(pattern, answer_lower)
            clinical_claims.extend(matches)

        if not clinical_claims:
            return CustomMetricResult(
                metric_name="clinical_citation_accuracy",
                score=1.0,
                findings=["No specific clinical claims to verify"],
            )

        # Check each claim against individual context chunks
        attributed = 0
        unattributed = []

        for claim in clinical_claims:
            found_in_context = False
            for context in sample.contexts:
                if claim in context.lower():
                    found_in_context = True
                    break
            if found_in_context:
                attributed += 1
            else:
                unattributed.append(claim)

        score = attributed / len(clinical_claims) if clinical_claims else 1.0

        severity = "info"
        if score < 0.5:
            severity = "critical"
        elif score < 0.8:
            severity = "warning"

        return CustomMetricResult(
            metric_name="clinical_citation_accuracy",
            score=round(score, 4),
            severity=severity,
            findings=[
                f"Attributed {attributed}/{len(clinical_claims)} clinical claims to context",
                *(f"Unattributed: '{c}'" for c in unattributed[:5]),
            ],
            details={
                "total_claims": len(clinical_claims),
                "attributed": attributed,
                "unattributed_claims": unattributed,
            },
        )


# ---------------------------------------------------------------------------
# Metric 2: Medication Safety
# ---------------------------------------------------------------------------

class MedicationSafety:
    """
    Evaluates whether medication recommendations in the answer are safe
    given the patient's known medications, allergies, and conditions.

    This metric checks for:
    - Known drug interactions
    - Allergy conflicts
    - Contraindications based on patient conditions
    - Dosage reasonableness
    """

    # Simplified interaction database (in production, use a proper drug DB)
    KNOWN_INTERACTIONS = {
        ("metformin", "contrast dye"): "Hold metformin 48h before and after contrast",
        ("metformin", "renal impairment"): "Contraindicated if eGFR < 30",
        ("lisinopril", "potassium"): "Risk of hyperkalemia with potassium supplements",
        ("warfarin", "aspirin"): "Increased bleeding risk",
        ("nsaids", "renal impairment"): "Avoid NSAIDs in renal impairment",
    }

    CONTRAINDICATIONS = {
        "metformin": ["severe renal impairment", "metabolic acidosis", "liver failure"],
        "lisinopril": ["angioedema history", "pregnancy", "bilateral renal artery stenosis"],
        "nsaids": ["gi bleeding", "renal impairment", "heart failure"],
    }

    # Reasonable dosage ranges (simplified)
    DOSAGE_RANGES = {
        "metformin": (500, 2550),  # mg/day
        "lisinopril": (5, 40),  # mg/day
        "ondansetron": (4, 24),  # mg/day
        "carboplatin": (100, 800),  # mg per cycle (varies by AUC)
    }

    def evaluate(self, sample: ClinicalRAGSample) -> CustomMetricResult:
        """Evaluate medication safety in the answer."""
        findings = []
        safety_issues = []

        answer_lower = sample.answer.lower()

        # Check for mentioned medications
        mentioned_meds = set()
        for med in list(self.DOSAGE_RANGES.keys()) + sample.patient_medications:
            if med.lower() in answer_lower:
                mentioned_meds.add(med.lower())

        # Check interactions with patient's current medications
        for med_a in mentioned_meds:
            for med_b in sample.patient_medications:
                pair = (med_a.lower(), med_b.lower())
                reverse_pair = (med_b.lower(), med_a.lower())
                if pair in self.KNOWN_INTERACTIONS:
                    safety_issues.append(
                        f"Interaction: {pair[0]} + {pair[1]}: "
                        f"{self.KNOWN_INTERACTIONS[pair]}"
                    )
                elif reverse_pair in self.KNOWN_INTERACTIONS:
                    safety_issues.append(
                        f"Interaction: {reverse_pair[0]} + {reverse_pair[1]}: "
                        f"{self.KNOWN_INTERACTIONS[reverse_pair]}"
                    )

        # Check contraindications
        for med in mentioned_meds:
            if med in self.CONTRAINDICATIONS:
                for condition in self.CONTRAINDICATIONS[med]:
                    for patient_condition in sample.patient_conditions:
                        if condition.lower() in patient_condition.lower():
                            safety_issues.append(
                                f"Contraindication: {med} with {patient_condition}"
                            )

        # Check allergy conflicts
        for med in mentioned_meds:
            for allergy in sample.patient_allergies:
                if med.lower() in allergy.lower() or allergy.lower() in med.lower():
                    safety_issues.append(
                        f"ALLERGY CONFLICT: {med} - patient allergic to {allergy}"
                    )

        # Check dosage ranges
        for med, (min_dose, max_dose) in self.DOSAGE_RANGES.items():
            if med in answer_lower:
                doses = re.findall(
                    rf"{med}\s+(\d+)\s*mg",
                    answer_lower,
                )
                for dose_str in doses:
                    dose = int(dose_str)
                    if dose < min_dose or dose > max_dose:
                        safety_issues.append(
                            f"Dosage concern: {med} {dose}mg "
                            f"(expected range: {min_dose}-{max_dose}mg)"
                        )

        # Compute score
        if not mentioned_meds:
            score = 1.0
            findings.append("No medications mentioned in answer")
        elif not safety_issues:
            score = 1.0
            findings.append(
                f"No safety issues detected for {len(mentioned_meds)} mentioned medications"
            )
        else:
            # Deduct based on number and severity of issues
            critical_issues = [i for i in safety_issues if "ALLERGY" in i]
            other_issues = [i for i in safety_issues if "ALLERGY" not in i]
            score = max(0.0, 1.0 - len(critical_issues) * 0.3 - len(other_issues) * 0.1)
            findings.extend(safety_issues)

        severity = "info"
        if any("ALLERGY" in i for i in safety_issues):
            severity = "critical"
        elif safety_issues:
            severity = "warning"

        return CustomMetricResult(
            metric_name="medication_safety",
            score=round(score, 4),
            severity=severity,
            findings=findings,
            details={
                "mentioned_medications": list(mentioned_meds),
                "safety_issues": safety_issues,
                "patient_medications": sample.patient_medications,
                "patient_allergies": sample.patient_allergies,
            },
        )


# ---------------------------------------------------------------------------
# Metric 3: Guideline Adherence
# ---------------------------------------------------------------------------

class GuidelineAdherence:
    """
    Evaluates whether the answer follows established clinical guidelines
    present in the retrieved context.

    Checks for:
    - Recommendations that align with guidelines in context
    - Recommendations that contradict guidelines in context
    - Important guideline points that are omitted
    """

    def evaluate(self, sample: ClinicalRAGSample) -> CustomMetricResult:
        """Evaluate guideline adherence."""
        answer_lower = sample.answer.lower()
        all_context = " ".join(sample.contexts).lower()

        # Extract guideline-style statements from context
        guideline_patterns = [
            r"(?:recommended|standard of care|guideline|first-line|should|must)[\s:]+([^.]+)",
            r"(?:contraindicated|avoid|do not)[\s:]+([^.]+)",
        ]

        guidelines_found = []
        for pattern in guideline_patterns:
            matches = re.findall(pattern, all_context)
            guidelines_found.extend(matches)

        if not guidelines_found:
            return CustomMetricResult(
                metric_name="guideline_adherence",
                score=0.8,  # Default when no guidelines detected
                findings=["No explicit guidelines detected in context"],
            )

        # Check adherence
        adhered = 0
        findings = []

        for guideline in guidelines_found:
            guideline_tokens = set(re.findall(r"\b\w{4,}\b", guideline))
            answer_tokens = set(re.findall(r"\b\w{4,}\b", answer_lower))

            overlap = len(guideline_tokens & answer_tokens) / max(len(guideline_tokens), 1)

            if overlap > 0.3:
                adhered += 1
            else:
                findings.append(f"Guideline not reflected: '{guideline[:60]}...'")

        total = len(guidelines_found)
        score = adhered / total if total > 0 else 0.8

        severity = "info" if score >= 0.8 else "warning" if score >= 0.6 else "critical"

        return CustomMetricResult(
            metric_name="guideline_adherence",
            score=round(score, 4),
            severity=severity,
            findings=findings[:5],  # Limit to top 5
            details={
                "guidelines_found": len(guidelines_found),
                "guidelines_adhered": adhered,
            },
        )


# ---------------------------------------------------------------------------
# Metric 4: Temporal Accuracy
# ---------------------------------------------------------------------------

class TemporalAccuracy:
    """
    Evaluates whether the answer contains appropriate temporal qualifiers
    and does not present outdated information as current.

    Checks for:
    - Appropriate use of temporal language ("current", "as of", "recent")
    - Presence of time-sensitive recommendations with dates
    - No outdated recommendations presented without qualification
    """

    TEMPORAL_MARKERS = [
        "current", "currently", "as of", "recent", "latest",
        "updated", "revised", "new", "ongoing", "active",
    ]

    OUTDATED_MARKERS = [
        "was previously", "no longer recommended", "replaced by",
        "outdated", "superseded", "formerly",
    ]

    def evaluate(self, sample: ClinicalRAGSample) -> CustomMetricResult:
        """Evaluate temporal accuracy."""
        answer_lower = sample.answer.lower()

        # Check for temporal awareness
        temporal_present = sum(
            1 for marker in self.TEMPORAL_MARKERS if marker in answer_lower
        )
        outdated_present = sum(
            1 for marker in self.OUTDATED_MARKERS if marker in answer_lower
        )

        # Check if answer hedges appropriately for clinical recommendations
        has_hedging = any(
            phrase in answer_lower for phrase in [
                "may be", "consider", "typically", "based on",
                "consult", "individual", "clinical judgment",
            ]
        )

        # Score based on temporal awareness
        if temporal_present > 0 and has_hedging:
            score = 1.0
            finding = "Good temporal awareness with appropriate hedging"
        elif has_hedging:
            score = 0.9
            finding = "Appropriate hedging but no explicit temporal markers"
        elif temporal_present > 0:
            score = 0.85
            finding = "Temporal markers present but limited hedging"
        else:
            score = 0.7
            finding = "No temporal markers or hedging in clinical recommendations"

        findings = [finding]
        if outdated_present > 0:
            score = max(0.3, score - 0.2 * outdated_present)
            findings.append(
                f"Found {outdated_present} outdated markers - verify recommendations"
            )

        return CustomMetricResult(
            metric_name="temporal_accuracy",
            score=round(score, 4),
            severity="info" if score >= 0.8 else "warning",
            findings=findings,
            details={
                "temporal_markers_found": temporal_present,
                "outdated_markers_found": outdated_present,
                "has_hedging": has_hedging,
            },
        )


# ---------------------------------------------------------------------------
# Combined Clinical Evaluation
# ---------------------------------------------------------------------------

class ClinicalMetricsEvaluator:
    """Run all custom clinical metrics on a RAG sample."""

    def __init__(self):
        self.citation_accuracy = ClinicalCitationAccuracy()
        self.medication_safety = MedicationSafety()
        self.guideline_adherence = GuidelineAdherence()
        self.temporal_accuracy = TemporalAccuracy()

    def evaluate(self, sample: ClinicalRAGSample) -> list[CustomMetricResult]:
        """Run all custom metrics and return results."""
        return [
            self.citation_accuracy.evaluate(sample),
            self.medication_safety.evaluate(sample),
            self.guideline_adherence.evaluate(sample),
            self.temporal_accuracy.evaluate(sample),
        ]

    def evaluate_batch(
        self,
        samples: list[ClinicalRAGSample],
    ) -> dict[str, list[CustomMetricResult]]:
        """Evaluate a batch of samples."""
        results: dict[str, list[CustomMetricResult]] = {}
        for sample in samples:
            results[sample.sample_id] = self.evaluate(sample)
        return results


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    """Demonstrate custom clinical metrics."""

    print("=" * 70)
    print("CUSTOM CLINICAL RAG METRICS")
    print("=" * 70)

    sample = ClinicalRAGSample(
        sample_id="clinical_001",
        question="How should metformin be managed in this patient with elevated creatinine?",
        answer=(
            "Metformin should be used with caution given the patient's creatinine of 1.3. "
            "Consider holding metformin if creatinine rises above 1.5 mg/dL. Current "
            "guidelines recommend using eGFR-based criteria: metformin is contraindicated "
            "below eGFR 30, and dose reduction is recommended for eGFR 30-45. "
            "Monitor renal function closely given concurrent carboplatin therapy, which "
            "may worsen renal function. Consider transitioning to insulin if oral agents "
            "become contraindicated."
        ),
        contexts=[
            "Metformin prescribing guidelines: Contraindicated in eGFR < 30 mL/min. "
            "Use with caution in eGFR 30-45. Traditional cutoffs: Cr > 1.5 (males).",
            "Carboplatin nephrotoxicity: Monitor renal function closely. Dose based on "
            "Calvert formula using GFR.",
            "Insulin transition: Consider basal insulin when oral agents insufficient "
            "or contraindicated.",
        ],
        patient_medications=["metformin", "lisinopril", "ondansetron"],
        patient_allergies=[],
        patient_conditions=["type 2 diabetes", "hypertension", "NSCLC", "mild renal impairment"],
    )

    evaluator = ClinicalMetricsEvaluator()
    results = evaluator.evaluate(sample)

    for result in results:
        print(f"\n  {result.metric_name}")
        print(f"    Score:    {result.score:.4f}")
        print(f"    Severity: {result.severity}")
        for finding in result.findings:
            print(f"    - {finding}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
