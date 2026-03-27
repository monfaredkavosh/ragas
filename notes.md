# RAGAS: Detailed Study Notes

## 1. Framework Architecture

RAGAS is built on the insight that RAG pipelines have two failure modes:
1. **Retrieval failure**: the wrong documents are retrieved
2. **Generation failure**: the model produces a bad answer despite good context

Each RAGAS metric targets one of these failure modes, allowing you to diagnose
where in the pipeline problems occur.

## 2. Metric Deep Dives

### 2.1 Faithfulness

**Definition**: The fraction of claims in the generated answer that can be
inferred from the retrieved context.

**Mathematical Foundation**:
```
faithfulness = |claims_supported_by_context| / |total_claims_in_answer|
```

**How it works** (LLM-based):
1. Extract individual claims/statements from the generated answer
2. For each claim, check if it can be inferred from the retrieved context
3. Count the fraction of supported claims

**When it matters**:
- Always matters in clinical applications
- Low faithfulness indicates hallucination risk
- A RAG system with low faithfulness is worse than no RAG (gives users
  false confidence in hallucinated content)

**Failure modes**:
- Model has strong priors that override retrieved context
- Retrieved context is ambiguous, model "fills in" with training data
- Context window overflow causes model to lose track of source material

### 2.2 Answer Relevancy

**Definition**: How relevant the generated answer is to the original question.

**Mathematical Foundation**:
```
# Generate N hypothetical questions that the answer would address
# Compute embedding similarity between generated questions and original question
answer_relevancy = mean(cosine_similarity(original_q, generated_q_i) for i in 1..N)
```

**How it works**:
1. Given the answer, generate N questions that the answer would address
2. Compute cosine similarity between embeddings of generated questions and
   the original question
3. Average the similarity scores

**When it matters**:
- When users ask specific clinical questions and expect focused answers
- Low relevancy means the model is "talking past" the question
- Common when retrieval pulls in tangentially related but ultimately
  off-topic documents

### 2.3 Context Precision

**Definition**: How relevant the retrieved contexts are to the question,
considering their ranking.

**Mathematical Foundation**:
```
# For each context chunk, determine if it is relevant
# Weight by position (higher-ranked chunks matter more)
context_precision = sum(precision_at_k * relevance_k) / |relevant_chunks|
```

**How it works**:
1. For each retrieved context chunk, determine if it is relevant to the question
2. Compute precision at each rank position
3. Average, weighted by relevance

**When it matters**:
- When using top-k retrieval (most common setup)
- Low precision means the retriever is noisy
- Impacts both quality (model confused by irrelevant context) and cost
  (more tokens processed = higher API costs)

### 2.4 Context Recall

**Definition**: How much of the ground truth answer can be attributed to the
retrieved context.

**Mathematical Foundation**:
```
# Decompose the ground truth answer into individual claims
# For each claim, check if it can be attributed to the retrieved context
context_recall = |gt_claims_attributable_to_context| / |total_gt_claims|
```

**How it works** (requires ground truth answer):
1. Decompose the ground truth answer into individual sentences/claims
2. For each ground truth claim, check if the retrieved context contains
   the information needed to support it
3. Compute the fraction of attributable claims

**When it matters**:
- When you have ground truth answers (e.g., expert-verified clinical responses)
- Low recall means the retriever is missing important documents
- In clinical settings, missing a relevant guideline could lead to
  incomplete or incorrect recommendations

## 3. Practical Considerations

### 3.1 Cost of Evaluation
- Each metric requires 1-3 LLM calls per sample
- For N samples with 4 metrics: approximately 4N-12N LLM calls
- Budget: ~$0.50-2.00 per sample with GPT-4 pricing
- Recommendation: evaluate on a representative sample (100-500 examples)

### 3.2 When to Run RAGAS
- After every retrieval pipeline change (chunking strategy, embedding model)
- After every prompt change
- After model upgrades
- Weekly regression checks in production

### 3.3 Setting Thresholds
- Start with the diagnostic table in the README
- Calibrate against human-evaluated examples
- Set alerts for drops > 5% from baseline
- Different thresholds for different use cases:
  - Clinical safety queries: faithfulness > 0.95
  - General clinical Q&A: faithfulness > 0.85
  - Patient education: answer relevancy > 0.90

### 3.4 Limitations of RAGAS
- Relies on LLM-as-judge (inherits LLM biases)
- Context recall requires ground truth answers (expensive to obtain)
- Metrics are not perfectly correlated with end-user satisfaction
- May not catch subtle clinical errors that require domain expertise

## 4. Custom Metrics for Clinical RAG

Beyond the standard RAGAS metrics, clinical RAG pipelines need:

1. **Clinical Citation Accuracy**: Does the answer correctly cite which
   guidelines or sources support each recommendation?

2. **Medication Safety**: Are medication recommendations consistent with
   retrieved contraindication and interaction data?

3. **Guideline Adherence**: Does the answer align with the latest clinical
   guidelines in the retrieved context?

4. **Patient Safety Score**: Does the answer avoid potentially harmful
   recommendations, even if they appear in (possibly outdated) context?

## 5. Key Takeaways

1. RAGAS evaluates the complete RAG pipeline, not just the generator
2. The four metrics form a diagnostic matrix for pipeline health
3. Faithfulness is the most critical metric for clinical applications
4. Context recall requires ground truth but provides the most actionable
   signal for retrieval improvement
5. Custom clinical metrics should complement standard RAGAS metrics
6. Run RAGAS continuously, not just at deployment time
