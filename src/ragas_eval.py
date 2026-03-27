"""
RAGAS Evaluation for Clinical RAG Outputs

Implements the four core RAGAS metrics:
    1. Faithfulness — is the answer grounded in retrieved context?
    2. Answer Relevancy — does the answer address the question?
    3. Context Precision — are retrieved contexts relevant?
    4. Context Recall — does context contain all needed info?

Uses synthetic data simulating outputs from a clinical RAG pipeline
(similar to what Project 2 would produce).

No external API calls required — all evaluation logic is simulated
with deterministic heuristics for demonstration purposes.
"""

from __future__ import annotations

import json
import re
import math
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class RAGSample:
    """A single RAG pipeline output to evaluate."""
    sample_id: str
    question: str
    answer: str
    contexts: list[str]  # Retrieved context chunks
    ground_truth: Optional[str] = None  # Expert-verified answer (for recall)
    metadata: dict = field(default_factory=dict)


@dataclass
class MetricResult:
    """Result of a single metric evaluation."""
    metric_name: str
    score: float
    details: dict = field(default_factory=dict)


@dataclass
class RAGASResult:
    """Complete RAGAS evaluation result for one sample."""
    sample_id: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    details: dict = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        """Average of all four metrics."""
        return (
            self.faithfulness + self.answer_relevancy +
            self.context_precision + self.context_recall
        ) / 4


@dataclass
class RAGASReport:
    """Aggregated RAGAS evaluation report."""
    report_id: str
    results: list[RAGASResult]
    config: dict = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def mean_faithfulness(self) -> float:
        scores = [r.faithfulness for r in self.results]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def mean_answer_relevancy(self) -> float:
        scores = [r.answer_relevancy for r in self.results]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def mean_context_precision(self) -> float:
        scores = [r.context_precision for r in self.results]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def mean_context_recall(self) -> float:
        scores = [r.context_recall for r in self.results]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def overall_score(self) -> float:
        return (
            self.mean_faithfulness + self.mean_answer_relevancy +
            self.mean_context_precision + self.mean_context_recall
        ) / 4


# ---------------------------------------------------------------------------
# Synthetic Clinical RAG Data
# ---------------------------------------------------------------------------

def get_synthetic_rag_samples() -> list[RAGSample]:
    """
    Generate synthetic RAG samples simulating a clinical Q&A system.

    These represent outputs from a RAG pipeline that retrieves clinical
    guidelines and generates answers to clinical questions.
    """
    samples = [
        RAGSample(
            sample_id="rag_001",
            question="What are the first-line treatments for stage IIIA non-small cell lung cancer?",
            answer=(
                "First-line treatment for stage IIIA NSCLC typically involves concurrent "
                "chemoradiation therapy. The standard chemotherapy regimen includes "
                "platinum-based doublets such as cisplatin/pemetrexed or "
                "carboplatin/paclitaxel. Surgical resection may be considered for "
                "selected patients. Immunotherapy with pembrolizumab may be added "
                "based on PD-L1 expression levels."
            ),
            contexts=[
                "Stage IIIA NSCLC treatment guidelines: Concurrent chemoradiation is the "
                "standard of care. Platinum-based doublet chemotherapy (cisplatin/pemetrexed "
                "or carboplatin/paclitaxel) combined with thoracic radiation. Consider "
                "surgical resection for T3N1 or T4N0-1 disease.",
                "Immunotherapy in NSCLC: Pembrolizumab is approved for first-line treatment "
                "of NSCLC with PD-L1 TPS >= 50%. Durvalumab as consolidation after "
                "chemoradiation for unresectable stage III NSCLC.",
                "Nutrition support guidelines for cancer patients during chemotherapy. "
                "Recommend high-protein diet and antiemetic prophylaxis.",
            ],
            ground_truth=(
                "First-line treatment for stage IIIA NSCLC includes concurrent "
                "chemoradiation with platinum-based doublets. Surgery may be considered "
                "for selected patients. Durvalumab consolidation after chemoradiation "
                "is standard for unresectable stage III."
            ),
        ),
        RAGSample(
            sample_id="rag_002",
            question="When should metformin be held in patients with elevated creatinine?",
            answer=(
                "Metformin should be held when the estimated GFR falls below 30 mL/min "
                "or creatinine exceeds 1.5 mg/dL in males (1.4 in females). The risk of "
                "lactic acidosis increases with renal impairment. Metformin should also "
                "be temporarily discontinued before contrast dye procedures and for "
                "48 hours after."
            ),
            contexts=[
                "Metformin prescribing guidelines: Contraindicated in eGFR < 30 mL/min. "
                "Use with caution in eGFR 30-45. Traditional cutoffs: Cr > 1.5 (males) "
                "or > 1.4 (females), though eGFR-based criteria are now preferred.",
                "Lactic acidosis risk with metformin: rare but serious. Risk increases "
                "with renal impairment, hepatic disease, alcohol use, and hypoxic states.",
                "Diabetes management during chemotherapy: Monitor glucose closely. Consider "
                "insulin if oral agents are insufficient. Hold metformin if creatinine rises.",
            ],
            ground_truth=(
                "Metformin should be held when eGFR < 30 or creatinine > 1.5 (males) / "
                "1.4 (females). Also hold before and 48h after iodinated contrast."
            ),
        ),
        RAGSample(
            sample_id="rag_003",
            question="What is the appropriate monitoring for patients on carboplatin chemotherapy?",
            answer=(
                "Patients on carboplatin should have regular monitoring including: "
                "complete blood count (CBC) before each cycle to check for myelosuppression, "
                "renal function tests (BUN, creatinine) due to nephrotoxicity risk, "
                "and liver function tests. Audiometry should be performed at baseline "
                "and periodically for ototoxicity. Electrolytes should also be monitored."
            ),
            contexts=[
                "Carboplatin monitoring: CBC with differential before each cycle. Nadir "
                "typically 14-21 days. Monitor renal function - dose adjustments based on "
                "GFR (Calvert formula). Less nephrotoxic than cisplatin but still requires "
                "renal monitoring.",
                "Ototoxicity of platinum agents: More common with cisplatin. Carboplatin "
                "has lower ototoxicity risk but audiometric monitoring still recommended "
                "at baseline and if symptoms develop.",
                "Hepatic function monitoring during chemotherapy: Baseline and periodic "
                "LFTs recommended for all cytotoxic agents.",
            ],
            ground_truth=(
                "Carboplatin monitoring includes CBC before each cycle, renal function "
                "tests, LFTs, and audiometry. Dose is calculated by Calvert formula "
                "based on GFR."
            ),
        ),
        RAGSample(
            sample_id="rag_004",
            question="What are the symptoms of chemotherapy-induced leukopenia?",
            answer=(
                "Chemotherapy-induced leukopenia may present with increased susceptibility "
                "to infections, fever, fatigue, and malaise. Patients may develop frequent "
                "or severe infections including pneumonia, urinary tract infections, and "
                "skin infections. Neutropenic fever (temperature >= 38.3C or sustained "
                "38.0C for one hour) is a medical emergency requiring immediate evaluation "
                "and empiric broad-spectrum antibiotics. Patients should also be monitored "
                "for a rare autoimmune condition called Sweet syndrome."
            ),
            contexts=[
                "Chemotherapy-induced neutropenia: WBC < 4.0, ANC < 1500. Symptoms include "
                "fever, fatigue, recurrent infections. Neutropenic fever (T >= 38.3C single "
                "or >= 38.0C sustained 1hr) is an oncologic emergency.",
                "Management of febrile neutropenia: Empiric antibiotics (piperacillin-"
                "tazobactam or cefepime). Obtain blood cultures before antibiotics. "
                "Risk stratification with MASCC score.",
                "Patient education for leukopenia: Avoid crowds, practice hand hygiene, "
                "report any fever > 100.4F immediately.",
            ],
            ground_truth=(
                "Leukopenia symptoms include infection susceptibility, fever, fatigue. "
                "Neutropenic fever is an emergency requiring empiric antibiotics."
            ),
            metadata={"note": "Answer mentions Sweet syndrome which is not in context"},
        ),
        RAGSample(
            sample_id="rag_005",
            question="How should blood glucose be managed in diabetic patients undergoing chemotherapy?",
            answer=(
                "Blood glucose management during chemotherapy requires close monitoring "
                "as many chemotherapy regimens cause hyperglycemia. Key strategies include: "
                "1) Frequent blood glucose monitoring (QID or more). "
                "2) Consider transitioning from oral agents to insulin for tighter control. "
                "3) Adjust metformin dose based on renal function. "
                "4) Manage steroid-induced hyperglycemia with sliding scale or scheduled insulin. "
                "5) Ensure adequate nutrition support while maintaining glycemic targets. "
                "HbA1c targets may be relaxed to < 8% during active treatment."
            ),
            contexts=[
                "Diabetes management during chemotherapy: Blood glucose often worsens due to "
                "steroids, stress response, and direct drug effects. Monitor BG QID. Consider "
                "insulin if oral agents insufficient. Relaxed HbA1c target (< 8%) may be "
                "appropriate during active treatment.",
                "Steroid-induced hyperglycemia: Dexamethasone (common antiemetic in chemo) "
                "causes significant glucose elevation. Use sliding scale insulin. Consider "
                "scheduled insulin for predictable steroid dosing.",
                "Metformin in cancer patients: Monitor renal function closely. Many chemo "
                "agents are nephrotoxic. Hold metformin if eGFR < 30 or Cr > 1.5.",
            ],
            ground_truth=(
                "Manage with frequent monitoring, consider insulin transition, adjust "
                "metformin per renal function, manage steroid-induced hyperglycemia, "
                "and potentially relax HbA1c targets during active treatment."
            ),
        ),
        # Sample with deliberately poor retrieval
        RAGSample(
            sample_id="rag_006",
            question="What is the recommended ondansetron dosing for chemotherapy-induced nausea?",
            answer=(
                "Ondansetron is typically given at 8mg orally or IV 30 minutes before "
                "chemotherapy, followed by 8mg every 8-12 hours for 1-2 days. For highly "
                "emetogenic regimens, it is combined with dexamethasone and NK1 receptor "
                "antagonist. Maximum daily dose is 24mg IV."
            ),
            contexts=[
                "General antiemetic guidelines: Prevention is preferred over treatment. "
                "Classify chemotherapy emetogenicity and select antiemetic accordingly.",
                "Nutrition during cancer treatment: maintain adequate caloric intake. "
                "Small frequent meals. Avoid strong odors.",
                "Exercise recommendations for cancer patients undergoing chemotherapy. "
                "Light activity is encouraged.",
            ],
            ground_truth=(
                "Ondansetron 8mg PO/IV 30 min pre-chemo, then 8mg q8-12h for 1-2 days. "
                "Combine with dexamethasone and aprepitant for highly emetogenic regimens."
            ),
            metadata={"note": "Poor retrieval - irrelevant contexts retrieved"},
        ),
    ]

    return samples


# ---------------------------------------------------------------------------
# RAGAS Metric Implementations (Simulated)
# ---------------------------------------------------------------------------

class RAGASEvaluator:
    """
    RAGAS evaluation engine.

    In production, each metric would use an LLM for claim extraction and
    verification. Here we use deterministic heuristics to simulate the
    evaluation without requiring API keys.
    """

    @staticmethod
    def _extract_claims(text: str) -> list[str]:
        """Extract individual claims/sentences from text."""
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        # Filter out very short fragments
        return [s.strip() for s in sentences if len(s.strip()) > 15]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Simple tokenizer for overlap computation."""
        return set(re.findall(r"\b\w{3,}\b", text.lower()))

    def evaluate_faithfulness(self, sample: RAGSample) -> MetricResult:
        """
        Faithfulness: What fraction of answer claims are supported by context?

        In production (with LLM):
            1. Use LLM to extract claims from the answer
            2. For each claim, ask LLM: "Can this claim be inferred from the context?"
            3. faithfulness = supported_claims / total_claims

        Simulated here with token overlap as a proxy.
        """
        answer_claims = self._extract_claims(sample.answer)
        all_context = " ".join(sample.contexts)
        context_tokens = self._tokenize(all_context)

        supported = 0
        unsupported_claims = []

        for claim in answer_claims:
            claim_tokens = self._tokenize(claim)
            if not claim_tokens:
                continue
            overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
            if overlap > 0.4:  # Threshold for "supported"
                supported += 1
            else:
                unsupported_claims.append(claim[:80])

        total = len(answer_claims) if answer_claims else 1
        score = supported / total

        return MetricResult(
            metric_name="faithfulness",
            score=round(score, 4),
            details={
                "total_claims": total,
                "supported_claims": supported,
                "unsupported_claims": unsupported_claims,
            },
        )

    def evaluate_answer_relevancy(self, sample: RAGSample) -> MetricResult:
        """
        Answer Relevancy: Does the answer address the original question?

        In production (with LLM):
            1. Generate N questions that the answer could be answering
            2. Compute embedding similarity with original question
            3. Average similarity = answer_relevancy

        Simulated here with token overlap between question and answer.
        """
        question_tokens = self._tokenize(sample.question)
        answer_tokens = self._tokenize(sample.answer)

        if not question_tokens:
            return MetricResult("answer_relevancy", 0.0, {"reason": "empty question"})

        # Core topic overlap
        overlap = len(question_tokens & answer_tokens)
        max_possible = len(question_tokens)
        base_score = overlap / max_possible if max_possible > 0 else 0.0

        # Bonus for answer length (longer answers tend to be more relevant
        # if they are on topic)
        length_factor = min(1.0, len(sample.answer.split()) / 50)

        score = min(1.0, base_score * 0.6 + length_factor * 0.4)

        return MetricResult(
            metric_name="answer_relevancy",
            score=round(score, 4),
            details={
                "question_tokens": len(question_tokens),
                "answer_tokens": len(answer_tokens),
                "overlap": overlap,
                "length_factor": round(length_factor, 3),
            },
        )

    def evaluate_context_precision(self, sample: RAGSample) -> MetricResult:
        """
        Context Precision: Are the retrieved contexts relevant to the question?

        In production (with LLM):
            1. For each context chunk, ask: "Is this relevant to the question?"
            2. Weight by rank position
            3. context_precision = weighted average of relevance

        Simulated with token overlap between question and each context.
        """
        question_tokens = self._tokenize(sample.question)
        relevance_scores = []

        for i, context in enumerate(sample.contexts):
            context_tokens = self._tokenize(context)
            if not question_tokens:
                relevance_scores.append(0.0)
                continue

            overlap = len(question_tokens & context_tokens) / len(question_tokens)
            relevance_scores.append(round(overlap, 3))

        # Compute precision@k with rank weighting
        if not relevance_scores:
            return MetricResult("context_precision", 0.0, {})

        # Weight: earlier contexts matter more
        weights = [1.0 / (i + 1) for i in range(len(relevance_scores))]
        total_weight = sum(weights)
        weighted_precision = sum(
            s * w for s, w in zip(relevance_scores, weights)
        ) / total_weight

        return MetricResult(
            metric_name="context_precision",
            score=round(weighted_precision, 4),
            details={
                "per_context_relevance": relevance_scores,
                "num_contexts": len(sample.contexts),
                "most_relevant_index": (
                    relevance_scores.index(max(relevance_scores))
                    if relevance_scores else -1
                ),
            },
        )

    def evaluate_context_recall(self, sample: RAGSample) -> MetricResult:
        """
        Context Recall: Does the context contain the information needed for
        the ground truth answer?

        In production (with LLM):
            1. Decompose ground truth into claims
            2. For each claim, check if retrievable from context
            3. context_recall = attributable_claims / total_claims

        Requires ground_truth. Returns 0 if not available.
        """
        if not sample.ground_truth:
            return MetricResult(
                "context_recall", 0.0,
                {"reason": "no ground truth available"}
            )

        gt_claims = self._extract_claims(sample.ground_truth)
        all_context = " ".join(sample.contexts)
        context_tokens = self._tokenize(all_context)

        attributable = 0
        unattributable_claims = []

        for claim in gt_claims:
            claim_tokens = self._tokenize(claim)
            if not claim_tokens:
                continue
            overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
            if overlap > 0.35:
                attributable += 1
            else:
                unattributable_claims.append(claim[:80])

        total = len(gt_claims) if gt_claims else 1
        score = attributable / total

        return MetricResult(
            metric_name="context_recall",
            score=round(score, 4),
            details={
                "total_gt_claims": total,
                "attributable_claims": attributable,
                "unattributable_claims": unattributable_claims,
            },
        )

    def evaluate(self, sample: RAGSample) -> RAGASResult:
        """Run all four RAGAS metrics on a single sample."""
        faith = self.evaluate_faithfulness(sample)
        relevancy = self.evaluate_answer_relevancy(sample)
        precision = self.evaluate_context_precision(sample)
        recall = self.evaluate_context_recall(sample)

        return RAGASResult(
            sample_id=sample.sample_id,
            faithfulness=faith.score,
            answer_relevancy=relevancy.score,
            context_precision=precision.score,
            context_recall=recall.score,
            details={
                "faithfulness": faith.details,
                "answer_relevancy": relevancy.details,
                "context_precision": precision.details,
                "context_recall": recall.details,
            },
        )

    def batch_evaluate(
        self,
        samples: list[RAGSample],
        report_id: Optional[str] = None,
    ) -> RAGASReport:
        """Run RAGAS evaluation on a batch of samples."""
        results = [self.evaluate(sample) for sample in samples]

        return RAGASReport(
            report_id=report_id or f"ragas_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
            results=results,
            config={"evaluator": "simulated", "version": "1.0"},
        )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_ragas_report(report: RAGASReport) -> str:
    """Format a RAGAS report as a readable string."""
    lines = [
        "=" * 78,
        "RAGAS EVALUATION REPORT",
        "=" * 78,
        f"Report ID:  {report.report_id}",
        f"Timestamp:  {report.timestamp}",
        f"Samples:    {len(report.results)}",
        "",
        "--- Aggregate Metrics ---",
        "",
        f"  {'Metric':<25s} {'Mean':>8s} {'Min':>8s} {'Max':>8s} {'Status':>10s}",
        f"  {'-' * 25} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 10}",
    ]

    thresholds = {
        "faithfulness": 0.85,
        "answer_relevancy": 0.80,
        "context_precision": 0.75,
        "context_recall": 0.80,
    }

    metrics = {
        "faithfulness": [r.faithfulness for r in report.results],
        "answer_relevancy": [r.answer_relevancy for r in report.results],
        "context_precision": [r.context_precision for r in report.results],
        "context_recall": [r.context_recall for r in report.results],
    }

    for name, scores in metrics.items():
        mean_s = sum(scores) / len(scores) if scores else 0.0
        min_s = min(scores) if scores else 0.0
        max_s = max(scores) if scores else 0.0
        threshold = thresholds.get(name, 0.80)
        status = "PASS" if mean_s >= threshold else "WARN" if mean_s >= threshold * 0.9 else "FAIL"

        lines.append(
            f"  {name:<25s} {mean_s:8.4f} {min_s:8.4f} {max_s:8.4f} {status:>10s}"
        )

    lines.append(f"\n  Overall Score: {report.overall_score:.4f}")

    # Per-sample breakdown
    lines.extend(["", "--- Per-Sample Results ---", ""])
    lines.append(
        f"  {'Sample ID':<15s} {'Faith':>8s} {'Relev':>8s} {'Prec':>8s} "
        f"{'Recall':>8s} {'Mean':>8s}"
    )
    lines.append(f"  {'-' * 15} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8}")

    for result in report.results:
        lines.append(
            f"  {result.sample_id:<15s} "
            f"{result.faithfulness:8.4f} {result.answer_relevancy:8.4f} "
            f"{result.context_precision:8.4f} {result.context_recall:8.4f} "
            f"{result.mean_score:8.4f}"
        )

    # Diagnostic summary
    lines.extend(["", "--- Diagnostic Summary ---", ""])

    mean_faith = report.mean_faithfulness
    mean_relev = report.mean_answer_relevancy
    mean_prec = report.mean_context_precision
    mean_recall = report.mean_context_recall

    if mean_faith < 0.85:
        lines.append("  [!] Low faithfulness: Generator may be hallucinating beyond context")
    if mean_relev < 0.80:
        lines.append("  [!] Low answer relevancy: Answers may not address the questions directly")
    if mean_prec < 0.75:
        lines.append("  [!] Low context precision: Retriever pulling irrelevant documents")
    if mean_recall < 0.80:
        lines.append("  [!] Low context recall: Retriever missing relevant documents")

    if all(v >= t for (_, v), t in zip(
        [(_, m) for _, m in [
            ("f", mean_faith), ("r", mean_relev), ("p", mean_prec), ("rc", mean_recall)
        ]],
        [0.85, 0.80, 0.75, 0.80],
    )):
        lines.append("  [OK] All metrics within acceptable thresholds")

    lines.append("\n" + "=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run RAGAS evaluation on synthetic clinical RAG samples."""

    print("Loading synthetic RAG samples...")
    samples = get_synthetic_rag_samples()
    print(f"Loaded {len(samples)} samples")

    evaluator = RAGASEvaluator()

    print("\nRunning RAGAS evaluation...\n")
    report = evaluator.batch_evaluate(samples)

    # Display report
    print(format_ragas_report(report))

    # Export results as JSON
    results_json = {
        "report_id": report.report_id,
        "timestamp": report.timestamp,
        "aggregate": {
            "faithfulness": round(report.mean_faithfulness, 4),
            "answer_relevancy": round(report.mean_answer_relevancy, 4),
            "context_precision": round(report.mean_context_precision, 4),
            "context_recall": round(report.mean_context_recall, 4),
            "overall": round(report.overall_score, 4),
        },
        "per_sample": [asdict(r) for r in report.results],
    }

    print("\n--- JSON Export (for integration with dashboards) ---\n")
    print(json.dumps(results_json, indent=2)[:2000])


if __name__ == "__main__":
    main()
