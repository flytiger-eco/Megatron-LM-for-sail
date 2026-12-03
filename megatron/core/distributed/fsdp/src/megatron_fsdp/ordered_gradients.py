# Copyright (c) 2026 NVIDIA CORPORATION.  All rights reserved.

"""Readiness and collective ordering for tracked gradient buckets."""

import hashlib
import json

import torch


class _OrderedGradients:
    """Drain ready ZeRO-2 buckets in the same order on all fixed DP replicas."""

    def __init__(self, model):
        if not model.track_grad_usage or model.dist_index.use_hybrid_fsdp:
            raise ValueError("Ordered ZeRO2 requires the fixed gradient-usage pool")
        self.model = model
        self.buffer = model.param_and_grad_buffer
        groups = self.buffer.parameter_groups
        bucket_sets = set()
        for bucket, group in enumerate(groups):
            if group.requires_grad and group.main_grad_buffer is not None:
                bundle = tuple(
                    sorted(
                        b
                        for b in self.buffer.bucket_to_bucket_group[bucket]
                        if groups[b].main_grad_buffer is not None
                    )
                )
                bucket_sets.add(bundle)

        # Prefer later forward units, whose gradients typically arrive first.
        # Root/output/embedding buckets may have a late-arriving shared gradient.
        def sort_key(bundle):
            units = [groups[b].fsdp_unit_id for b in bundle]
            return (-min((u if u is not None else -1) for u in units), bundle)

        self.bundles = []
        for bundle in sorted(bucket_sets, key=sort_key):
            params = [param for b in bundle for param in groups[b].params]
            if any(
                not p.requires_grad or not model._reduces_grad_every_backward(p) for p in params
            ):
                raise ValueError(
                    "All members of an ordered bucket must shard gradients each backward"
                )
            self.bundles.append(params)
        self.owner = {p: i for i, group in enumerate(self.bundles) for p in group}
        if len(self.owner) != sum(map(len, self.bundles)):
            raise ValueError("Overlapping FSDP gradient bucket groups")
        self.expected = self.owner.keys()
        manifest = [
            [(self.buffer.param_to_name[p], tuple(p.shape)) for p in group]
            for group in self.bundles
        ]
        digest = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
        signatures = [None] * torch.distributed.get_world_size(model.grad_usage_group)
        torch.distributed.all_gather_object(signatures, digest, group=model.grad_usage_group)
        if len(set(signatures)) != 1:
            raise ValueError("Fixed FSDP pool disagrees on the reduce-scatter order")
        self.reset()

    def reset(self):
        self.next = 0
        self.seen = set()
        self.missing = [len(group) for group in self.bundles]

    def submit(self, params):
        for p in params:
            if p in self.seen:
                raise RuntimeError("Gradient was ready twice in the same backward")
            self.seen.add(p)
            self.missing[self.owner[p]] -= 1
        while self.next < len(self.bundles) and self.missing[self.next] == 0:
            # Only the native pipeline launches collectives and reclaims storage.
            self.model.grad_reduce_pipeline.reduce_gradients(
                self.bundles[self.next],
                suggested_queue_capacity=self.model.suggested_RS_queue_capacity,
                outer_fsdp_group_grad_reduce=False,
            )
            self.next += 1

    def finish(self, params):
        if len(params) != len(self.expected) or set(params) != self.expected:
            raise RuntimeError(
                "Final native ZeRO2 reduction did not cover every trainable parameter"
            )
        # The stock root callback has now accumulated late gradients and zero-filled
        # missing local branches. Every rank drains the exact same remaining bundles.
        self.submit(p for p in params if p not in self.seen)
        if self.next != len(self.bundles):
            raise RuntimeError("Incomplete ordered gradient reduction")
        self.reset()
