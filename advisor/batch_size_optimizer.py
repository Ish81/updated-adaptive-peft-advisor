
class BatchSizeOptimizer:

    @staticmethod
    def suggest(
        available_vram_gib,
        reference_vram_gib,
        reference_batch_size,
        effective_batch_size=16
    ):

        available = float(available_vram_gib)
        required = float(reference_vram_gib)

        reference_batch = int(reference_batch_size)
        effective_batch = int(effective_batch_size)

        if min(required, reference_batch, effective_batch) <= 0:
            raise ValueError("Invalid reference configuration.")

        if available < required:

            return {
                "status": "insufficient_reference_memory",
                "suggested_batch_size": None,
                "gradient_accumulation_steps": None
            }

        # Conservative exploratory batch-size candidates.
        # This is not a validated memory scaling model.

        memory_ratio = available / required

        batch_limit = min(
            effective_batch,
            int(reference_batch * memory_ratio)
        )

        candidates = [
            b for b in range(1, effective_batch + 1)
            if effective_batch % b == 0
            and b <= batch_limit
            and b >= reference_batch
        ]

        suggested = max(
            candidates,
            default=reference_batch
        )

        return {
            "status": "exploratory_suggestion",
            "reference_batch_size": reference_batch,
            "suggested_batch_size": suggested,
            "gradient_accumulation_steps":
                effective_batch // suggested,
            "effective_batch_size": effective_batch,
            "memory_ratio": memory_ratio,
            "requires_gpu_validation": True
        }
