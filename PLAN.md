# TTS² ACL Submission Plan

**Deadline**: 15 days from now
**Target**: ACL 2025

---

## Timeline Overview

```
Day 1-3:   Core experiments (TTS² full results)
Day 4-7:   Baseline implementations & comparisons
Day 8-10:  Ablation studies & analysis
Day 11-13: Paper writing
Day 14:    Polish & internal review
Day 15:    Final submission
```

---

## Phase 1: Core Experiments (Day 1-3)

### Day 1: TTS² Main Results
- [ ] Run V3 on Spider-dev (all models: qwen3-4b, qwen3-30b, qwen3b, qwen7b)
- [ ] Run V3 on Spider-test
- [ ] Run V3 on BIRD
- [ ] Collect execution accuracy (EX) and exact match (EM) metrics

### Day 2: V1/V2 Baselines (Internal)
- [ ] Run V1 (RSA) on Spider-dev, BIRD
- [ ] Run V2 (Execution) on Spider-dev, BIRD
- [ ] Document V1 → V2 → V3 improvement

### Day 3: Detector Variants
- [ ] V3 with base model (no STaR, no GRPO)
- [ ] V3 with STaR-only detector
- [ ] V3 with STaR+GRPO detector
- [ ] Compile main results table

**Deliverable**: Main results table (Table 1)

---

## Phase 2: Baseline Comparisons (Day 4-7)

### Day 4: Prompt-based Methods
- [ ] **DIN-SQL** implementation/reproduction
  - Paper: https://arxiv.org/abs/2304.11015
  - Key: Schema linking + decomposition
- [ ] **DAIL-SQL** implementation/reproduction
  - Paper: https://arxiv.org/abs/2308.15363
  - Key: Question-SQL pair selection

### Day 5: Multi-Agent & Recent SOTA
- [ ] **MAC-SQL** (if code available)
  - Paper: https://arxiv.org/abs/2312.11242
  - Key: Selector + Decomposer + Refiner agents
- [ ] **CHESS**
  - Paper: https://arxiv.org/abs/2405.16755
  - Key: Contextual schema filtering

### Day 6: Self-Correction Baselines
- [ ] **Self-Refine** adaptation for SQL
  - Paper: https://arxiv.org/abs/2303.17651
  - Implement: Generate → Feedback → Refine loop
- [ ] **Self-Debug** adaptation for SQL
  - Paper: https://arxiv.org/abs/2304.05128
  - Implement: Generate → Execute → Debug loop

### Day 7: Results Compilation
- [ ] Run all baselines on Spider-dev, BIRD
- [ ] Ensure fair comparison (same base model where possible)
- [ ] Create comparison table

**Deliverable**: Baseline comparison table (Table 2)

---

## Phase 3: Ablation Studies (Day 8-10)

### Day 8: Scaling Analysis
- [ ] **K scaling**: K ∈ {2, 4, 8, 16, 32} with fixed M=4, T=3
- [ ] **M scaling**: M ∈ {1, 2, 4, 8} with fixed K=16, T=3
- [ ] **T scaling**: T ∈ {1, 2, 3, 4, 5} with fixed K=16, M=4
- [ ] Plot: Accuracy vs Compute (FLOPs or tokens generated)

### Day 9: Component Ablation
- [ ] V3 w/o LLM Verifier (use execution only)
- [ ] V3 w/o Target Mutation (random mutation)
- [ ] V3 w/o Early Stopping
- [ ] V3 w/o Aggregated Mutation (single candidate)
- [ ] V3 w/o Over-generation

### Day 10: Analysis
- [ ] Error analysis: What types of errors does TTS² fix?
- [ ] Case study: 3-5 examples showing evolution process
- [ ] Compute efficiency analysis: tokens/accuracy trade-off

**Deliverable**:
- Scaling curves (Figure 2)
- Ablation table (Table 3)
- Case study examples (Figure 3)

---

## Phase 4: Paper Writing (Day 11-13)

### Day 11: Structure & Introduction
- [ ] Create paper skeleton (LaTeX)
- [ ] Write Abstract (200 words)
- [ ] Write Introduction
  - Motivation: LLMs still make errors on complex SQL
  - Insight: Test-time compute can improve quality
  - Contribution summary (3 points)
- [ ] Write Related Work
  - Text2SQL methods
  - Test-time scaling / self-correction
  - RL for code generation

### Day 12: Method & Experiments
- [ ] Write Method section
  - Problem formulation
  - V3 algorithm (with pseudocode)
  - Detector training (STaR + GRPO)
- [ ] Write Experiments section
  - Setup (datasets, metrics, baselines)
  - Main results
  - Baseline comparisons
  - Ablation studies
- [ ] Create all figures and tables

### Day 13: Analysis & Conclusion
- [ ] Write Analysis section
  - Scaling behavior
  - Error analysis
  - Case studies
- [ ] Write Conclusion
- [ ] Write Limitations section
- [ ] Complete Appendix
  - Prompt templates
  - Hyperparameters
  - Additional results

**Deliverable**: Complete paper draft

---

## Phase 5: Polish & Submit (Day 14-15)

### Day 14: Internal Review
- [ ] Proofread entire paper
- [ ] Check all numbers are correct
- [ ] Verify reproducibility (commands in appendix)
- [ ] Check formatting (ACL template)
- [ ] Send to co-authors/advisors for quick review

### Day 15: Final Submission
- [ ] Address any feedback
- [ ] Final proofread
- [ ] Prepare supplementary materials
- [ ] Submit to OpenReview/ARR

---

## Key Results to Report

### Main Table (Table 1): TTS² Results
```
| Model      | Method | Spider-dev | Spider-test | BIRD |
|------------|--------|------------|-------------|------|
| Qwen3-4B   | V1     | ?          | ?           | ?    |
| Qwen3-4B   | V2     | ?          | ?           | ?    |
| Qwen3-4B   | V3     | ?          | ?           | ?    |
| Qwen3-30B  | V3     | ?          | ?           | ?    |
```

### Baseline Comparison (Table 2)
```
| Method       | Type          | Spider-dev | BIRD |
|--------------|---------------|------------|------|
| DIN-SQL      | Prompt        | ?          | ?    |
| DAIL-SQL     | Prompt        | ?          | ?    |
| MAC-SQL      | Multi-Agent   | ?          | ?    |
| Self-Refine  | Self-Correct  | ?          | ?    |
| Self-Debug   | Self-Correct  | ?          | ?    |
| TTS² (Ours)  | Test-Time     | ?          | ?    |
```

### Ablation (Table 3)
```
| Variant                    | Spider-dev | BIRD |
|----------------------------|------------|------|
| TTS² Full (V3)             | ?          | ?    |
| - w/o LLM Verifier         | ?          | ?    |
| - w/o Target Mutation      | ?          | ?    |
| - w/o Early Stopping       | ?          | ?    |
| - w/o STaR Training        | ?          | ?    |
| - w/o GRPO Training        | ?          | ?    |
```

---

## Risk Mitigation

### If baselines take too long:
- Use reported numbers from papers (cite properly)
- Focus on Self-Refine/Self-Debug (easier to implement)
- Prioritize ablations over all baselines

### If results are not SOTA:
- Emphasize scaling analysis (unique contribution)
- Focus on efficiency (accuracy per compute)
- Highlight specific improvements (complex queries, JOINs, etc.)

### If writing takes too long:
- Use bullet points first, prose later
- Reuse text from related work surveys
- Focus on Method + Experiments first

---

## Daily Checklist Template

```
Day N: [Date]
Morning:
- [ ] Task 1
- [ ] Task 2

Afternoon:
- [ ] Task 3
- [ ] Task 4

Evening:
- [ ] Review progress
- [ ] Plan next day

Blockers:
-

Notes:
-
```

---

## Resources

### Papers to Cite
1. Spider: Yu et al., 2018
2. BIRD: Li et al., 2023
3. DIN-SQL: Pourreza & Rafiei, 2023
4. DAIL-SQL: Gao et al., 2023
5. Self-Refine: Madaan et al., 2023
6. Self-Debug: Chen et al., 2023
7. STaR: Zelikman et al., 2022
8. GRPO: Shao et al., 2024

### Code References
- DIN-SQL: https://github.com/MohammadrezaPourreza/Few-shot-NL2SQL-with-prompting
- DAIL-SQL: https://github.com/BeachWang/DAIL-SQL
- MAC-SQL: https://github.com/wbbeyourself/MAC-SQL

---

**Good luck! Stay focused, one day at a time.**
