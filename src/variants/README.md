# Variant Overview

This directory contains the two canonical multi-turn variants:

- `self-evolve`
- `co-evolve`

Legacy names such as `iteration` and `lineage` are not supported.

## Self-Evolve

`self-evolve` is the generator-only refinement path.

Workflow:

```text
Round 0: generate K candidates
         execute all SQL
         add candidates to the pool

Round 1+: select M pool candidates
          build the next prompt
          generate refined SQL
          execute and add back to the pool

Final: pick the best executable candidate
```

Key points:

- no LLM critic in the loop
- selection strategy is `random` for `no_exec` and `exec_first` for `exec`
- prompt styles are `no_exec` and `exec`

## Co-Evolve

`co-evolve` is the critic-guided refinement path.

Workflow:

```text
Round 0: generate K candidates
         run critic diagnosis and routing

Round 1+: select mutation bases
          build diagnosis-aware prompts
          generate revised SQL
          execute and score

Final: choose the strongest candidate after critic-guided refinement
```

Key points:

- uses critic diagnosis and structured repair targets
- can run with experience mode via `--use-experience`
- training mode may use env-only or gold-assisted teacher context

## Core Arguments

| Argument | Meaning | Typical values |
|----------|---------|----------------|
| `--method` | Variant name | `self-evolve`, `co-evolve` |
| `--prompt-style` | Self-evolve prompt style | `no_exec`, `exec` |
| `--K` | Rollouts per round | `8`, `16` |
| `--M` | Mutation bases / aggregate samples | `1`, `4`, `16` |
| `--T` | Number of rounds | `5` |

## Shell Usage

```bash
# self-evolve without execution evidence in the prompt
VERSION=self-evolve PROMPT_STYLE=no_exec bash sh/multi_turn/self-evolve/bird_full.sh

# self-evolve with execution evidence
VERSION=self-evolve PROMPT_STYLE=exec bash sh/multi_turn/self-evolve/bird_full.sh

# co-evolve
VERSION=co-evolve bash sh/multi_turn/co-evolve/bird_full.sh

# co-evolve with experience mode
VERSION=adaptive bash sh/multi_turn/co-evolve/bird_full.sh
```
