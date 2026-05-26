"""
Test all cluster and non-cluster selection/scoring modes.

Tests:
1. Non-cluster mode: softmax_sampling() - samples M individual candidates
2. Cluster scoring mode: score propagation within clusters
3. Cluster sampling mode: softmax_sampling_clusters() - samples M clusters
4. Uniform cluster sampling: uniform_cluster_sampling() - uniform samples M clusters
"""

import random
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List
from collections import defaultdict

from base.critic import _propagate_cluster_scores
from memory.selection import (
    softmax_sampling,
    softmax_sampling_clusters,
    uniform_cluster_sampling,
)


@dataclass
class MockCandidate:
    """Mock candidate for testing."""
    sql: str
    utility: float = 0.0
    valid: bool = True
    exec_info: Dict[str, Any] = field(default_factory=dict)
    selection_count: int = 0
    created_iter: int = 0
    raw_score: float = 0.0
    verifier_scores: Dict = field(default_factory=dict)
    next_target: str = ""
    targets: list = field(default_factory=list)
    issues: str = ""
    reasoning: str = ""
    discrepancy_summary: str = ""
    root_causes: list = field(default_factory=list)
    requirement_checklist: list = field(default_factory=list)
    matches_reference_semantics: Any = None
    used_reference_signal: Any = None
    verifier_raw_response: str = ""


def _reference_softmax_sampling(
    candidates: List,
    num_groups: int,
    M: int,
    iteration: int,
    T: int,
    seed: int,
    use_linear_decay: bool,
    temperature_start: float,
    temperature_end: float,
    temperature_default: float,
    score_offset: float,
) -> List[List]:
    """Softmax sampling over individual candidates."""
    eligible = list(candidates)
    if not eligible:
        return []

    if use_linear_decay:
        if T <= 2:
            temperature = temperature_start
        else:
            position = (iteration - 1) / (T - 2)
            temperature = temperature_start - (temperature_start - temperature_end) * position
    else:
        temperature = temperature_default

    utility_scores = np.array([c.utility for c in eligible], dtype=np.float64)
    utility_scores = (utility_scores + score_offset) / temperature
    utility_scores = utility_scores - utility_scores.max()
    probs = np.exp(utility_scores)
    probs = probs / probs.sum()

    rng = np.random.RandomState(seed + iteration)
    groups = []
    selected_set = set()

    for g in range(num_groups):
        if len(eligible) <= M:
            group = list(eligible)
        else:
            indices = rng.choice(len(eligible), size=M, replace=False, p=probs)
            group = [eligible[i] for i in indices]
        groups.append(group)

        for cand in group:
            cand_id = id(cand)
            if cand_id not in selected_set:
                selected_set.add(cand_id)
                cand.selection_count += 1

    return groups


def _reference_softmax_sampling_clusters(
    candidates: List,
    M: int,
    iteration: int,
    T: int,
    seed: int,
    use_linear_decay: bool,
    temperature_start: float,
    temperature_end: float,
    temperature_default: float,
    score_offset: float,
) -> List:
    """Softmax sampling over clusters."""
    clusters = defaultdict(list)
    for cand in candidates:
        result_hash = cand.exec_info.get('result_hash')
        if result_hash and cand.valid:
            clusters[result_hash].append(cand)

    if not clusters:
        return []

    cluster_reps = []
    for cluster_members in clusters.values():
        rep = max(cluster_members, key=lambda c: c.utility)
        cluster_reps.append(rep)

    if len(cluster_reps) <= M:
        return cluster_reps

    if use_linear_decay:
        if T <= 2:
            temperature = temperature_start
        else:
            position = (iteration - 1) / (T - 2)
            temperature = temperature_start - (temperature_start - temperature_end) * position
    else:
        temperature = temperature_default

    utility_scores = np.array([rep.utility for rep in cluster_reps], dtype=np.float64)
    utility_scores = (utility_scores + score_offset) / temperature
    utility_scores = utility_scores - utility_scores.max()
    probs = np.exp(utility_scores)
    probs = probs / probs.sum()

    rng = np.random.RandomState(seed + iteration)
    indices = rng.choice(len(cluster_reps), size=M, replace=False, p=probs)
    selected = [cluster_reps[i] for i in indices]

    for rep in selected:
        rep.selection_count += 1

    return selected


def _reference_uniform_cluster_sampling(
    candidates: List,
    M: int,
    seed: int,
    strategy: str = 'random',
) -> List:
    """Uniform sampling from clusters."""
    if strategy == 'exec_first':
        pool = [c for c in candidates if c.exec_info.get('has_result', False)]
        if not pool:
            pool = candidates
    else:
        pool = candidates

    clusters = defaultdict(list)
    for c in pool:
        result_hash = c.exec_info.get('result_hash')
        if result_hash:
            clusters[result_hash].append(c)

    if not clusters:
        return []

    cluster_reps = []
    for cluster_members in clusters.values():
        rep = max(cluster_members, key=lambda c: c.created_iter)
        cluster_reps.append(rep)

    if len(cluster_reps) <= M:
        return cluster_reps

    rng = random.Random(seed)
    return rng.sample(cluster_reps, M)


def _reference_propagate_cluster_scores(candidates: List, scored_reps: List) -> None:
    """Propagate scores from representatives to cluster members."""
    rep_scores = {}
    for rep in scored_reps:
        result_hash = rep.exec_info.get('result_hash')
        if result_hash and hasattr(rep, 'raw_score'):
            rep_scores[result_hash] = rep

    for cand in candidates:
        result_hash = cand.exec_info.get('result_hash')
        if result_hash and result_hash in rep_scores:
            rep = rep_scores[result_hash]
            cand.raw_score = rep.raw_score
            cand.verifier_scores = rep.verifier_scores
            cand.next_target = rep.next_target
            cand.targets = rep.targets
            cand.issues = rep.issues
            cand.reasoning = rep.reasoning


def create_mock_candidates(n: int, num_clusters: int = 3) -> list:
    """Create mock candidates with different execution results (clusters)."""
    candidates = []
    for i in range(n):
        cluster_id = i % num_clusters
        cand = MockCandidate(
            sql=f"SELECT * FROM table WHERE id = {i}",
            utility=float(i),
            valid=True,
            exec_info={
                'result_hash': f"hash_{cluster_id}",
                'has_result': True,
                'status': 'valid_nonempty',
            },
            created_iter=i,
        )
        candidates.append(cand)
    return candidates


def test_non_cluster_softmax_sampling():
    """Test 1: Non-cluster mode - samples M individual candidates."""
    print("\n" + "="*70)
    print("Test 1: Non-cluster softmax_sampling (samples M candidates)")
    print("="*70)

    candidates = create_mock_candidates(n=12, num_clusters=3)
    M = 4
    num_groups = 3

    groups = softmax_sampling(
        candidates=candidates,
        num_groups=num_groups,
        M=M,
        iteration=1,
        T=5,
        seed=42,
        use_linear_decay=False,
        temperature_start=1.0,
        temperature_end=1.0,
        temperature_default=1.0,
        score_offset=1.0,
    )

    print(f"Input: {len(candidates)} candidates, {num_groups} groups, M={M}")
    print(f"Output: {len(groups)} groups")
    for i, group in enumerate(groups):
        print(f"  Group {i+1}: {len(group)} candidates")
        hashes = [c.exec_info['result_hash'] for c in group]
        print(f"    Result hashes: {hashes}")

    assert len(groups) == num_groups
    for group in groups:
        assert len(group) == M

    print("✓ Test passed: Samples individual candidates across groups")


def test_cluster_softmax_sampling():
    """Test 2: Cluster sampling mode - samples M clusters."""
    print("\n" + "="*70)
    print("Test 2: Cluster softmax_sampling_clusters (samples M clusters)")
    print("="*70)

    candidates = create_mock_candidates(n=12, num_clusters=4)
    M = 3

    selected = softmax_sampling_clusters(
        candidates=candidates,
        M=M,
        iteration=1,
        T=5,
        seed=42,
        use_linear_decay=False,
        temperature_start=1.0,
        temperature_end=1.0,
        temperature_default=1.0,
        score_offset=1.0,
    )

    print(f"Input: {len(candidates)} candidates, 4 clusters, M={M}")
    print(f"Output: {len(selected)} cluster representatives")
    for i, rep in enumerate(selected):
        print(f"  Rep {i+1}: utility={rep.utility}, hash={rep.exec_info['result_hash']}")

    unique_hashes = set(c.exec_info['result_hash'] for c in selected)
    print(f"Unique clusters selected: {len(unique_hashes)}")

    assert len(selected) == M
    assert len(unique_hashes) == M

    print("✓ Test passed: Samples M unique clusters")


def test_uniform_cluster_sampling():
    """Test 3: Uniform cluster sampling."""
    print("\n" + "="*70)
    print("Test 3: Uniform cluster sampling")
    print("="*70)

    candidates = create_mock_candidates(n=15, num_clusters=5)
    M = 3

    selected = uniform_cluster_sampling(
        candidates=candidates,
        M=M,
        seed=42,
        strategy='random',
    )

    print(f"Input: {len(candidates)} candidates, 5 clusters, M={M}")
    print(f"Output: {len(selected)} cluster representatives")

    unique_hashes = set(c.exec_info['result_hash'] for c in selected)
    print(f"Unique clusters selected: {len(unique_hashes)}")

    assert len(selected) == M
    assert len(unique_hashes) == M

    print("✓ Test passed: Uniform samples M unique clusters")


def test_cluster_scoring_propagation():
    """Test 4: Cluster scoring mode - score propagation."""
    print("\n" + "="*70)
    print("Test 4: Cluster scoring mode - score propagation")
    print("="*70)

    candidates = []
    for i in range(6):
        cluster_id = i // 2
        cand = MockCandidate(
            sql=f"SELECT * FROM table WHERE id = {i}",
            utility=float(i),
            exec_info={'result_hash': f"hash_{cluster_id}"},
        )
        candidates.append(cand)

    scored_reps = []
    for cluster_id in range(3):
        rep = candidates[cluster_id * 2]
        rep.raw_score = 10.0 - cluster_id
        rep.verifier_scores = {'alignment': 9}
        rep.next_target = "SELECT"
        rep.issues = f"Issue {cluster_id}"
        scored_reps.append(rep)

    print(f"Input: {len(candidates)} candidates in 3 clusters")
    _propagate_cluster_scores(candidates, scored_reps)

    print("After propagation:")
    for i, cand in enumerate(candidates):
        print(f"  Cand {i}: score={cand.raw_score}, hash={cand.exec_info['result_hash']}")

    for i in range(0, 6, 2):
        assert candidates[i].raw_score == candidates[i+1].raw_score

    print("✓ Test passed: Scores propagated correctly within clusters")


if __name__ == "__main__":
    print("Testing all cluster and non-cluster modes...")

    test_non_cluster_softmax_sampling()
    test_cluster_softmax_sampling()
    test_uniform_cluster_sampling()
    test_cluster_scoring_propagation()

    print("\n" + "="*70)
    print("All tests passed! ✓")
    print("="*70)
