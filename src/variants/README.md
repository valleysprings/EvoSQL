
# Descriptions for iteration / lineage variants in $TTS^2$

## Workflow

### Iteration Algorithm

```
Round 0: Generate K candidates with elicit prompt
         Execute all SQL against database
         Add to pool (deduplication by normalized SQL)

Round 1+: Select M candidates from pool (exec_first or random)
          Build aggregation prompt (with/without exec info)
          Generate K new candidates
          Execute and add to pool

Final: Select best candidate from pool (by execution validity)
```

Key Features:
- Markovian aggregation (no LLM scoring)
- Selection strategies: `exec_first` (prefer valid results) or `random`
- Prompt styles: `exec` (with execution info) or `rsa` (SQL only)
- Full history pool or Markovian (last round only)

### Lineage Algorithm

```
Round 0: Generate K candidates with decomposition prompt
         Extract skeleton from majority consensus
         Check consistency → Route decision

Router:  if consistent → Skip mutation
         else → Enter mutation loop

Round 1+: Detector identifies mutation target (SELECT/JOIN/WHERE/GROUP/...)
          Controlled mutation based on target
          LLM verifier scoring (0-10)
          Select by confidence using softmax (linear annealing)

Final: Majority voting on final candidates
```

### Lineage with Experience Mode (`--use-experience`)

```
Round 0: Pre-evaluate difficulty → Decide auxiliary groups
         Generate K candidates (some groups generate auxiliary SQL)
         Execute all SQLs
         Store: Solutions → pool.candidates, Auxiliary → pool.experience

Round 1+: Parallel Score + Decide (single vLLM call)
          - Score all candidates + experience (usefulness)
          - Decide next round strategy (which groups generate auxiliary)
          Softmax sampling (candidates) + Top-K (experience)
          Mutation with accumulated experience context

Final: Greedy top-M selection (Best-of-N to be implemented)

Key Features:
- Critic FIRST evaluates difficulty and decides generation strategy
- Experience accumulates across rounds and distributes to all groups
- Parallel Score + Decide reduces vLLM calls
- Temporal decay (gamma^Δt) + Consistency bonus for scoring
- Linear annealing for exploration-exploitation tradeoff
```

## Selection Scheme



```python
# 1. Temporal Decay
decayed_score = score × gamma^(current_iter - timestamp)

# 2. Consistency Bonus
bonus = weight × 10 × (count_same_result / total_valid)
# Max bonus = 0.6 × 10 × 1.0 = +5 points

# 3. Final Confidence
final_confidence = mean(decayed_scores) + consistency_bonus

# 4. Softmax Annealing (Exploration → Exploitation)
decay_factor = 10.0 → 2.5  (linear)
prob_i = exp((conf_i + 0.1) / decay_factor) / Σ exp(...)
```

## Early Stopping (3-Level)

| Level | Trigger | Action |
|-------|---------|--------|
| **Level 1: Candidate** | confidence ≥ 10 or target=NONE | Stop mutation (keep in pool) |
| **Level 2: Problem** | High-conf ≥ 50% and consistent ≥ 50% | Stop this problem |
| **Level 3: Global** | Active problems < 10% | Terminate evolution |

## Parameters

### Core Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Generator model path | (required) |
| `--critic-model` | Separate critic model | None |
| `--dataset` | spider-dev / spider-test / bird / synsql | spider-dev |
| `--method` | iteration / lineage | lineage |
| `--output` | Output directory | (required) |

### Self-Evolve Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--K` | Rollouts per iteration | 8 |
| `--M` | Samples for aggregation | 4 |
| `--M-list` | Multi-M mode ("1,2,4") | None |
| `--T` | Total iterations | 5 |
| `--temperature` | Sampling temperature | 1.0 |
| `--gamma` | Temporal decay factor | 0.9 |
| `--consistency-weight` | Consistency bonus weight | 0.6 |

### Shell Script Parameters

Use `VERSION=lineage` or `VERSION=adaptive` (maps to `--method lineage --use-experience`) to switch methods:

```bash
# Standard Lineage
VERSION=lineage bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh

# Lineage with experience mode
VERSION=adaptive bash sh/multi_turn/standard/bird/origin/qwen3-4b.sh
```