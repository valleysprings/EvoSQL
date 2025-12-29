"""
Mini-batch Pipeline for CPU-GPU overlap.

Provides a mixin class for batched execution that overlaps CPU (SQL execution)
with GPU (vLLM generation) for improved throughput.

Usage:
    class MyEvolve(BaseSelfEvolve, PipelineMixin):
        def __init__(self, ...):
            super().__init__(...)
            self.batch_size = 32  # Required attribute

        def run_iteration(self, ...):
            if self.use_batched_pipeline:
                self.run_elicit_batched(...)
            else:
                # Original non-batched flow
                pass

Expected attributes on the class:
    - batch_size: int (>0 for batched, <=0 for non-batched)
    - logger: Logger instance with step(), detail(), info() methods
    - time_logger: TimeLogger instance
    - vllm_logger: VLLMLogger instance
    - llm: vLLM model instance
    - build_prompt(problem, iteration, **kwargs): Prompt builder method
    - generate_candidates(prompts, K, temp, max_tokens): Generation method
    - _execute_to_pool(...): SQL execution method
"""

from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import threading


class PipelineMixin:
    """
    Mixin class providing mini-batch pipeline methods.

    Designed to be mixed into BaseSelfEvolve subclasses.
    Overlaps CPU execution with GPU generation for better throughput.
    """

    # =========================================================================
    # Utility methods
    # =========================================================================

    @staticmethod
    def get_batches(items: List, batch_size: int) -> List[List]:
        """
        Split items into batches.

        Args:
            items: List of items to batch
            batch_size: Size of each batch (<=0 means single batch)

        Returns:
            List of batches
        """
        if batch_size <= 0 or batch_size >= len(items):
            return [items]
        return [items[i:i+batch_size] for i in range(0, len(items), batch_size)]

    @property
    def use_batched_pipeline(self) -> bool:
        """Check if batched pipeline should be used."""
        batch_size = getattr(self, 'batch_size', -1)
        return batch_size > 0

    # =========================================================================
    # Elicit phase batched execution
    # =========================================================================

    def run_elicit_batched(
        self,
        problems: List[Dict],
        K: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
    ) -> int:
        """
        Run elicit phase with mini-batch pipeline.

        Pipeline overlaps CPU execution with GPU generation:
        - Batch 1: [Generate] -> [Execute (background)]
        - Batch 2:            [Generate] -> [Execute (background)]
        - ...
        - Wait for all executions

        Args:
            problems: List of problem dicts
            K: Number of candidates to generate per problem
            temperature: Sampling temperature
            max_tokens: Max tokens per generation
            iteration: Current iteration number

        Returns:
            Total number of candidates added to pools
        """
        batch_size = getattr(self, 'batch_size', len(problems))
        batches = self.get_batches(list(range(len(problems))), batch_size)
        n_batches = len(batches)

        self.logger.info(f"[Pipeline] Processing {len(problems)} problems in {n_batches} batches (batch_size={batch_size})")

        # Thread pool for background CPU execution
        executor = ThreadPoolExecutor(max_workers=2)
        pending_futures = []

        # Lock for thread-safe pool updates
        pool_lock = threading.Lock()

        def execute_batch_async(batch_problems, batch_responses, batch_idx):
            """Execute SQL in background thread."""
            n_added = self._execute_to_pool(
                batch_problems, batch_responses,
                source="elicit", iteration=iteration,
                thread_lock=pool_lock
            )
            return batch_idx, n_added

        total_added = 0

        for batch_idx, prob_indices in enumerate(batches):
            batch_problems = [problems[i] for i in prob_indices]
            batch_prompts = [self.build_prompt(p, 0) for p in batch_problems]

            # GPU: Generate K candidates for this batch
            self.logger.step(f"[vLLM] Batch {batch_idx+1}/{n_batches}: Generate {len(batch_problems)} x {K} candidates")
            batch_responses = self.generate_candidates(batch_prompts, K, temperature, max_tokens)

            # CPU: Start execution in background (overlaps with next batch's generation)
            future = executor.submit(execute_batch_async, batch_problems, batch_responses, batch_idx)
            pending_futures.append(future)

        # Wait for all CPU executions to complete
        self.logger.step(f"[CPU] Waiting for {len(pending_futures)} batch executions to complete...")
        for future in as_completed(pending_futures):
            batch_idx, n_added = future.result()
            total_added += n_added
            self.logger.detail(f"Batch {batch_idx+1} execution complete: {n_added} candidates added")

        executor.shutdown(wait=True)
        self.logger.detail(f"Total candidates added: {total_added}")

        return total_added

    # =========================================================================
    # Mutation phase batched execution
    # =========================================================================

    def run_mutation_batched(
        self,
        problems: List[Dict],
        mutation_prompts: List[str],
        mutation_metadata: List[Dict],
        M: int,
        temperature: float,
        max_tokens: int,
        iteration: int,
    ) -> int:
        """
        Run mutation phase with mini-batch pipeline.

        IMPORTANT: Batches by PROBLEMS, not by prompts.
        Each batch contains all prompts for a group of problems.
        This ensures complete problem processing per batch.

        Example with batch_size=5, 10 problems, K=16:
        - Batch 1: problems 0-4, all their prompts (up to 5x16=80 prompts)
        - Batch 2: problems 5-9, all their prompts (up to 5x16=80 prompts)

        Args:
            problems: List of all problem dicts
            mutation_prompts: List of mutation prompts
            mutation_metadata: List of metadata dicts with 'prob_idx'
            M: Number of outputs per prompt
            temperature: Sampling temperature
            max_tokens: Max tokens per generation
            iteration: Current iteration number

        Returns:
            Total number of candidates added to pools
        """
        from vllm import SamplingParams

        batch_size = getattr(self, 'batch_size', len(problems))

        # Group prompts by problem index
        prompts_by_problem = defaultdict(list)  # prob_idx -> [(prompt, metadata), ...]
        for prompt, meta in zip(mutation_prompts, mutation_metadata):
            prob_idx = meta['prob_idx']
            prompts_by_problem[prob_idx].append((prompt, meta))

        # Get unique problem indices that have prompts
        active_prob_indices = sorted(prompts_by_problem.keys())
        n_active = len(active_prob_indices)

        # Batch by problems, not prompts
        problem_batches = self.get_batches(active_prob_indices, batch_size)
        n_batches = len(problem_batches)

        total_prompts = len(mutation_prompts)
        self.logger.info(f"[Pipeline] Processing {n_active} active problems ({total_prompts} prompts) in {n_batches} batches")

        executor = ThreadPoolExecutor(max_workers=2)
        pending_futures = []
        pool_lock = threading.Lock()

        def execute_batch_async(batch_outputs, batch_metadata, batch_idx):
            n_added = self._execute_to_pool(
                problems, batch_outputs, batch_metadata,
                source="mutation", iteration=iteration,
                thread_lock=pool_lock
            )
            return batch_idx, n_added

        mutation_params = SamplingParams(n=M, temperature=temperature, max_tokens=max_tokens)
        total_added = 0

        for batch_idx, prob_indices in enumerate(problem_batches):
            # Collect all prompts for problems in this batch
            batch_prompts = []
            batch_metadata_list = []
            for prob_idx in prob_indices:
                for prompt, meta in prompts_by_problem[prob_idx]:
                    batch_prompts.append(prompt)
                    batch_metadata_list.append(meta)

            if not batch_prompts:
                continue

            # GPU: Generate mutations for all prompts of this problem batch
            self.logger.step(f"[vLLM] Batch {batch_idx+1}/{n_batches}: {len(prob_indices)} problems, {len(batch_prompts)} x {M} mutations")
            batch_outputs = self.llm.generate(batch_prompts, mutation_params)

            # Log vLLM call
            batch_responses = [[o.text for o in out.outputs] for out in batch_outputs]
            self.vllm_logger.log_call(
                phase=f"mutation_batch{batch_idx}",
                prompts=batch_prompts,
                responses=batch_responses,
                sampling_params={'n': M, 'temperature': temperature},
                iteration=iteration
            )

            # CPU: Start execution in background
            future = executor.submit(execute_batch_async, batch_outputs, batch_metadata_list, batch_idx)
            pending_futures.append(future)

        # Wait for all executions
        self.logger.step(f"[CPU] Waiting for {len(pending_futures)} batch executions...")
        for future in as_completed(pending_futures):
            batch_idx, n_added = future.result()
            total_added += n_added
            self.logger.detail(f"Batch {batch_idx+1} complete: {n_added} added")

        executor.shutdown(wait=True)
        return total_added
