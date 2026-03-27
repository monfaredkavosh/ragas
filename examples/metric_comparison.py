"""
RAG Configuration Comparison Using RAGAS Metrics

Compares different RAG pipeline configurations:
    - Config A: Baseline (chunk_size=512, top_k=3, basic embeddings)
    - Config B: Optimized (chunk_size=256, top_k=5, fine-tuned embeddings)
    - Config C: Hybrid (chunk_size=256, top_k=5, hybrid search with BM25)

Uses synthetic evaluation results to demonstrate how RAGAS metrics
guide RAG pipeline optimization decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RAGConfig:
    """A RAG pipeline configuration to evaluate."""
    name: str
    description: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    embedding_model: str
    search_type: str  # "dense", "sparse", "hybrid"
    reranking: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass
class ConfigMetrics:
    """RAGAS metrics for a single configuration."""
    config_name: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    latency_ms: float = 0.0
    cost_per_query: float = 0.0

    @property
    def overall_score(self) -> float:
        return (
            self.faithfulness + self.answer_relevancy +
            self.context_precision + self.context_recall
        ) / 4

    @property
    def safety_score(self) -> float:
        """Weighted score emphasizing faithfulness and recall (safety-critical)."""
        return (
            self.faithfulness * 0.4 +
            self.context_recall * 0.3 +
            self.answer_relevancy * 0.2 +
            self.context_precision * 0.1
        )


# ---------------------------------------------------------------------------
# Synthetic Configuration Results
# ---------------------------------------------------------------------------

CONFIGS = [
    RAGConfig(
        name="baseline_v1",
        description="Baseline: 512-token chunks, top-3 dense retrieval",
        chunk_size=512,
        chunk_overlap=50,
        top_k=3,
        embedding_model="text-embedding-ada-002",
        search_type="dense",
    ),
    RAGConfig(
        name="optimized_v2",
        description="Optimized: 256-token chunks, top-5, better embeddings",
        chunk_size=256,
        chunk_overlap=30,
        top_k=5,
        embedding_model="text-embedding-3-small",
        search_type="dense",
        reranking=True,
    ),
    RAGConfig(
        name="hybrid_v3",
        description="Hybrid: 256-token chunks, top-5, hybrid BM25 + dense",
        chunk_size=256,
        chunk_overlap=30,
        top_k=5,
        embedding_model="text-embedding-3-small",
        search_type="hybrid",
        reranking=True,
    ),
]

# Simulated RAGAS results for each configuration
CONFIG_METRICS = [
    ConfigMetrics(
        config_name="baseline_v1",
        faithfulness=0.78,
        answer_relevancy=0.82,
        context_precision=0.65,
        context_recall=0.72,
        latency_ms=180,
        cost_per_query=0.0032,
    ),
    ConfigMetrics(
        config_name="optimized_v2",
        faithfulness=0.87,
        answer_relevancy=0.85,
        context_precision=0.81,
        context_recall=0.84,
        latency_ms=245,
        cost_per_query=0.0048,
    ),
    ConfigMetrics(
        config_name="hybrid_v3",
        faithfulness=0.91,
        answer_relevancy=0.88,
        context_precision=0.86,
        context_recall=0.89,
        latency_ms=310,
        cost_per_query=0.0055,
    ),
]


# ---------------------------------------------------------------------------
# Comparison Analysis
# ---------------------------------------------------------------------------

def compute_deltas(
    baseline: ConfigMetrics,
    candidate: ConfigMetrics,
) -> dict[str, float]:
    """Compute metric deltas between baseline and candidate."""
    return {
        "faithfulness": round(candidate.faithfulness - baseline.faithfulness, 4),
        "answer_relevancy": round(candidate.answer_relevancy - baseline.answer_relevancy, 4),
        "context_precision": round(candidate.context_precision - baseline.context_precision, 4),
        "context_recall": round(candidate.context_recall - baseline.context_recall, 4),
        "overall": round(candidate.overall_score - baseline.overall_score, 4),
        "safety": round(candidate.safety_score - baseline.safety_score, 4),
        "latency_ms": round(candidate.latency_ms - baseline.latency_ms, 1),
        "cost_per_query": round(candidate.cost_per_query - baseline.cost_per_query, 4),
    }


def diagnose_config(metrics: ConfigMetrics) -> list[str]:
    """Generate diagnostic insights for a configuration."""
    issues = []

    if metrics.faithfulness < 0.85:
        issues.append(
            f"Low faithfulness ({metrics.faithfulness:.2f}): "
            f"Generator may be hallucinating beyond retrieved context"
        )
    if metrics.answer_relevancy < 0.80:
        issues.append(
            f"Low answer relevancy ({metrics.answer_relevancy:.2f}): "
            f"Answers may not address the clinical question directly"
        )
    if metrics.context_precision < 0.75:
        issues.append(
            f"Low context precision ({metrics.context_precision:.2f}): "
            f"Retriever pulling irrelevant documents (noisy retrieval)"
        )
    if metrics.context_recall < 0.80:
        issues.append(
            f"Low context recall ({metrics.context_recall:.2f}): "
            f"Retriever missing relevant clinical guidelines"
        )
    if metrics.latency_ms > 300:
        issues.append(
            f"High latency ({metrics.latency_ms:.0f}ms): "
            f"May not meet clinical workflow time requirements"
        )

    if not issues:
        issues.append("All metrics within acceptable thresholds")

    return issues


def recommend_config(all_metrics: list[ConfigMetrics]) -> str:
    """Recommend the best configuration based on metrics."""
    # For clinical applications, prioritize safety score
    best_safety = max(all_metrics, key=lambda m: m.safety_score)
    best_overall = max(all_metrics, key=lambda m: m.overall_score)
    best_latency = min(all_metrics, key=lambda m: m.latency_ms)

    lines = [
        "Recommendation Analysis:",
        f"  Best Safety Score:  {best_safety.config_name} ({best_safety.safety_score:.4f})",
        f"  Best Overall Score: {best_overall.config_name} ({best_overall.overall_score:.4f})",
        f"  Best Latency:       {best_latency.config_name} ({best_latency.latency_ms:.0f}ms)",
        "",
    ]

    if best_safety.config_name == best_overall.config_name:
        lines.append(
            f"  RECOMMENDATION: {best_safety.config_name} -- best on both safety and overall quality."
        )
    else:
        lines.append(
            f"  RECOMMENDATION: {best_safety.config_name} -- prioritize safety for clinical use, "
            f"even though {best_overall.config_name} has higher overall score."
        )

    # Cost-benefit analysis
    cheapest = min(all_metrics, key=lambda m: m.cost_per_query)
    most_expensive = max(all_metrics, key=lambda m: m.cost_per_query)
    cost_increase = most_expensive.cost_per_query - cheapest.cost_per_query
    quality_increase = most_expensive.overall_score - cheapest.overall_score

    if quality_increase > 0:
        cost_per_point = cost_increase / quality_increase
        lines.append(
            f"\n  Cost-Benefit: upgrading from {cheapest.config_name} to {most_expensive.config_name} "
            f"costs ${cost_increase:.4f}/query more for +{quality_increase:.4f} quality improvement "
            f"(${cost_per_point:.4f} per quality point)."
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def display_comparison() -> None:
    """Display a comprehensive comparison of RAG configurations."""

    print("=" * 78)
    print("RAG CONFIGURATION COMPARISON USING RAGAS METRICS")
    print("=" * 78)

    # Configuration details
    print("\n--- Configurations ---\n")
    for config in CONFIGS:
        print(f"  {config.name}:")
        print(f"    {config.description}")
        print(
            f"    chunk_size={config.chunk_size}, top_k={config.top_k}, "
            f"search={config.search_type}, reranking={config.reranking}"
        )

    # Metrics comparison table
    print("\n--- RAGAS Metrics Comparison ---\n")
    header = (
        f"  {'Config':<18s} {'Faith':>8s} {'Relev':>8s} {'Prec':>8s} "
        f"{'Recall':>8s} {'Overall':>9s} {'Safety':>8s} {'Latency':>9s} {'Cost':>8s}"
    )
    print(header)
    print(f"  {'-' * 18} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 9} {'-' * 8} {'-' * 9} {'-' * 8}")

    for m in CONFIG_METRICS:
        print(
            f"  {m.config_name:<18s} {m.faithfulness:8.4f} {m.answer_relevancy:8.4f} "
            f"{m.context_precision:8.4f} {m.context_recall:8.4f} {m.overall_score:9.4f} "
            f"{m.safety_score:8.4f} {m.latency_ms:7.0f}ms ${m.cost_per_query:.4f}"
        )

    # Delta analysis
    baseline = CONFIG_METRICS[0]
    print(f"\n--- Deltas vs Baseline ({baseline.config_name}) ---\n")

    for m in CONFIG_METRICS[1:]:
        deltas = compute_deltas(baseline, m)
        print(f"  {m.config_name}:")
        for metric, delta in deltas.items():
            direction = "+" if delta > 0 else ""
            status = ""
            if metric in ("faithfulness", "answer_relevancy", "context_precision",
                          "context_recall", "overall", "safety"):
                status = " [BETTER]" if delta > 0 else " [WORSE]" if delta < 0 else ""
            elif metric == "latency_ms":
                status = " [SLOWER]" if delta > 0 else " [FASTER]"
            elif metric == "cost_per_query":
                status = " [MORE EXPENSIVE]" if delta > 0 else " [CHEAPER]"

            print(f"    {metric:<22s} {direction}{delta}{status}")
        print()

    # Diagnostics per config
    print("--- Configuration Diagnostics ---\n")
    for m in CONFIG_METRICS:
        print(f"  {m.config_name}:")
        issues = diagnose_config(m)
        for issue in issues:
            print(f"    - {issue}")
        print()

    # Recommendation
    print("--- " + "=" * 40 + " ---\n")
    print(recommend_config(CONFIG_METRICS))

    # Visual bar chart
    print("\n--- Visual Comparison (Overall Score) ---\n")
    max_bar = 40
    for m in CONFIG_METRICS:
        bar_len = int(m.overall_score * max_bar)
        bar = "#" * bar_len
        print(f"  {m.config_name:<18s} |{bar:<{max_bar}s}| {m.overall_score:.4f}")

    print("\n" + "=" * 78)
    print("COMPARISON COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    display_comparison()
