# """
# Router Prompt Templates for Experience Mode.

# Contains routing templates used when use_experience=True:
# - PRE_EVALUATE_GROUPS_TEMPLATE: Round 0 difficulty assessment and strategy routing
# - DECIDE_NEXT_ROUND_TEMPLATE: Round 1+ strategy decisions based on candidates/experience
# - SCORE_EXPERIENCE_TEMPLATE: Experience usefulness scoring

# Prompt building functions are in base/critic.py (critic_router, critic_experience).
# """

# # ==============================================================================
# # PRE-EVALUATE GROUPS TEMPLATE (Round 0)
# # ==============================================================================

# PRE_EVALUATE_GROUPS_TEMPLATE = """You are a SQL task analyzer.

# ## Task
# Analyze the question and decide:
# 1. Problem difficulty (easy/medium/hard)
# 2. How many groups (out of {num_groups}) should generate auxiliary SQL
# 3. What type of auxiliary SQL is needed

# ## Database Schema
# {schema}

# ## Question
# {question}

# ## Difficulty Criteria
# - **Easy**: Single table, simple filter -> 0 auxiliary groups
# - **Medium**: 2-3 tables, joins -> 0-1 auxiliary groups
# - **Hard**: Multi-hop, ambiguous values, complex joins -> 1-{max_auxiliary} auxiliary groups

# ## Auxiliary Types
# - **value_check**: Verify specific values exist
# - **count_check**: Count rows to validate assumptions
# - **schema_explore**: Explore table relationships
# - **result_verify**: Check intermediate results

# ## Auxiliary Position (Router Strategy)
# Choose where to allocate auxiliary groups among {num_groups} total groups:
# - **A**: Start position (0% - simplest approach)
# - **B**: Early-mid position (25% - slightly more complex)
# - **C**: Mid position (50% - moderate complexity)
# - **D**: Late position (75% - most complex approach)

# ## Output Format
# ```json
# {{
#   "difficulty": "easy|medium|hard",
#   "num_auxiliary_groups": 0|1|2,
#   "auxiliary_position": "A|B|C|D",
#   "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
#   "suggestions": ["what to check 1", "what to check 2"]
# }}
# ```
# """

# # ==============================================================================
# # DECIDE NEXT ROUND STRATEGY TEMPLATE (Round 1+)
# # ==============================================================================

# DECIDE_NEXT_ROUND_TEMPLATE = """You are a SQL task strategist.

# ## Task
# Based on current candidates and experience, decide next round's generation strategy.

# ## Database Schema
# {schema}

# ## Question
# {question}

# ## Current Candidates Summary
# {candidates_summary}

# ## Accumulated Experience
# {experience_summary}

# ## Decision Criteria
# - If candidates are mostly correct (high scores) -> fewer auxiliary groups (0-1)
# - If candidates have errors or low scores -> more auxiliary groups (1-2)
# - If experience is insufficient -> prioritize schema_explore or value_check
# - If logic errors dominate -> prioritize result_verify

# ## Auxiliary Types
# - **value_check**: Verify specific values exist
# - **count_check**: Count rows to validate assumptions
# - **schema_explore**: Explore table relationships
# - **result_verify**: Check intermediate results

# ## Auxiliary Position (Router Strategy)
# Choose where to allocate auxiliary groups among {num_groups} total groups:
# - **A**: Start position (0% - simplest approach)
# - **B**: Early-mid position (25% - slightly more complex)
# - **C**: Mid position (50% - moderate complexity)
# - **D**: Late position (75% - most complex approach)

# ## Output Format
# ```json
# {{
#   "analysis": "brief analysis of current state",
#   "num_auxiliary_groups": 0|1|2,
#   "auxiliary_position": "A|B|C|D",
#   "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
#   "suggestions": ["what to check 1", "what to check 2"]
# }}
# ```
# """

# # ==============================================================================
# # EXPERIENCE SCORING TEMPLATE
# # ==============================================================================

# SCORE_EXPERIENCE_TEMPLATE = """You are a SQL quality evaluator.

# ## Task
# Score ALL experience entries for their usefulness in solving the question.

# ## Database Schema
# {schema}

# ## Question
# {question}

# ## Experience to Evaluate
# {experience_section}

# ## Scoring Rubrics (0-10)
# | Score | Usefulness |
# |-------|------------|
# | 10 | Critical insight for solving |
# | 7-9 | Very helpful information |
# | 4-6 | Somewhat useful |
# | 1-3 | Not helpful |

# ## Output Format
# **IMPORTANT**:
# - All score values (usefulness) must be **integers** (not strings)
# - The "reason" field must be a **single string** (not an array)

# ```json
# {{
#   "experience_scores": [
#     {{"id": 1, "usefulness": 8, "reason": "reveals correct table relationship"}},
#     ...
#   ]
# }}
# ```
# """
