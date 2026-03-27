# RAGAS: Retrieval Augmented Generation Assessment for Clinical RAG

Implementation of the RAGAS evaluation framework for assessing clinical RAG pipelines end-to-end. Evaluates both retrieval quality and generation quality with four complementary metrics, plus custom clinical metrics for medication safety and guideline adherence.

## Four Core RAGAS Metrics

![RAGAS Metrics](docs/images/ragas_metrics.png)

RAGAS is built on the insight that RAG pipelines have two independent failure modes -- retrieval failure (wrong documents) and generation failure (bad answer despite good context). Each metric targets a specific failure mode:

| Metric | Formula | Target | Diagnoses |
|--------|---------|--------|-----------|
| **Faithfulness** | supported_claims / total_claims | > 0.85 | Generator hallucinating beyond context |
| **Answer Relevancy** | mean(cos_sim(Q, Q'_i)) | > 0.80 | Generator not addressing the question |
| **Context Precision** | weighted precision@k | > 0.75 | Retriever pulling irrelevant documents |
| **Context Recall** | gt_attributable / total_gt | > 0.80 | Retriever missing relevant documents |

### Diagnostic Matrix

| Faith | Relev | Prec | Recall | Diagnosis |
|-------|-------|------|--------|-----------|
| High | High | High | High | Healthy pipeline |
| Low | High | High | High | Generator hallucinating despite good context |
| High | Low | High | High | Generator not addressing the question |
| High | High | Low | High | Noisy retrieval but generator filters well |
| High | High | High | Low | Missing relevant documents |
| Low | Low | Low | Low | Systemic pipeline failure |

## RAGAS Metrics Across Configurations

![Metric Scores](docs/images/metric_scores.png)

Radar chart comparing three RAG configurations across all four metrics. The hybrid configuration (BM25 + dense retrieval with reranking) dominates on all dimensions, with the most dramatic improvement in context precision (+0.21 over baseline).

## Configuration Comparison

![Config Comparison](docs/images/config_comparison.png)

Grouped bar chart showing how different RAG pipeline configurations perform across each metric:

| Configuration | Faith | Relev | Prec | Recall | Overall | Latency | Cost |
|---------------|-------|-------|------|--------|---------|---------|------|
| **Baseline v1** | 0.780 | 0.820 | 0.650 | 0.720 | 0.743 | 180ms | $0.0032 |
| **Optimized v2** | 0.870 | 0.850 | 0.810 | 0.840 | 0.843 | 245ms | $0.0048 |
| **Hybrid v3** | 0.910 | 0.880 | 0.860 | 0.890 | 0.885 | 310ms | $0.0055 |

The hybrid configuration is recommended for clinical use: +0.143 overall improvement over baseline at an acceptable latency cost (310ms). The faithfulness improvement from 0.78 to 0.91 directly reduces hallucination risk in clinical answers.

## Project Structure

```
10-ragas/
  src/
    ragas_eval.py             # Core RAGAS evaluation engine (4 metrics)
    custom_metrics.py         # Clinical-specific metrics (citation, safety, guideline, temporal)
  examples/
    sample_eval_results.json  # Pre-computed evaluation results
    metric_comparison.py      # RAG configuration comparison analysis
  inputs/
    rag_triples.json          # 5 query-context-answer triples with ground truth
  outputs/
    ragas_scores.json         # RAGAS scores per sample and aggregate
    metric_comparison.json    # Configuration comparison with deltas and recommendation
  scripts/
    generate_figures.py       # Generate all diagrams in docs/images/
  docs/images/
    ragas_metrics.png         # 4-metric diagram with formulas and descriptions
    metric_scores.png         # Radar chart across configurations
    config_comparison.png     # Grouped bar chart with threshold lines
  notes.md                    # Detailed study notes on RAGAS framework
```

## Quick Start

```bash
# Run RAGAS evaluation on synthetic clinical samples
python src/ragas_eval.py

# Run custom clinical metrics
python src/custom_metrics.py

# Compare RAG configurations
python examples/metric_comparison.py

# Regenerate figures
python scripts/generate_figures.py
```

## Custom Clinical Metrics

Beyond the four standard RAGAS metrics, clinical RAG pipelines need domain-specific evaluation:

1. **Clinical Citation Accuracy** -- Are clinical claims (dosages, thresholds, recommendations) traceable to specific retrieved context chunks?
2. **Medication Safety** -- Do medication recommendations account for the patient's current medications, allergies, and conditions?
3. **Guideline Adherence** -- Does the answer align with clinical guidelines present in the retrieved context?
4. **Temporal Accuracy** -- Does the answer use appropriate temporal qualifiers and avoid presenting outdated information as current?

## Key Takeaways

1. **RAGAS evaluates the complete pipeline**, not just the generator. A RAG system can fail at retrieval, generation, or both.
2. **Faithfulness is the most critical metric for clinical applications.** A RAG system with low faithfulness is worse than no RAG because it gives users false confidence in hallucinated content.
3. **The four metrics form a diagnostic matrix.** Different metric patterns point to different root causes, enabling targeted optimization.
4. **Context precision drives both quality and cost.** Noisy retrieval means more irrelevant tokens processed per query, increasing API costs without improving answers.
5. **Run RAGAS continuously.** Pipeline health can degrade when embedding models are updated, chunking strategies change, or the knowledge base grows.

## License

MIT License. See [LICENSE](LICENSE) for details.
