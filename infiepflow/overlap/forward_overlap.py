"""Overlap LSA replica copies with expert forward and backward GEMMs."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import torch

from ..communication.weight_sync import ExpertWeightAddressBook, WeightSync


@dataclass(frozen=True)
class PreparedOverlapSchedule:
    owner: object
    layer_key: int
    version: int
    plan: object
    schedule: object

    def validate(self, owner, layer_key, version, plan):
        if (self.owner is not owner or self.layer_key != layer_key or
                self.version != version or self.plan is not plan):
            raise RuntimeError('Cached overlap schedule belongs to a different runtime/layer/plan/version')
        return self.schedule


class PackedForwardGemmAdapter:
    def __init__(self, reference_gemm, sync):
        self.reference_gemm = reference_gemm
        self.sync = sync
        self.active = None
        self.verify = os.environ.get('INFIEPFLOW_OVERLAP_VERIFY', '0') == '1'
        self.reference_weights = None

    @contextmanager
    def scope(self, linears):
        if self.active is not None:
            raise RuntimeError('Overlapping expert forward invocations')
        self.active, self.component = linears, 0
        try:
            yield
            if self.component != 2:
                raise RuntimeError('Expected FC1 and FC2 forward GEMMs')
        finally:
            self.active = None

    def packed_forward(self, linear, inp, splits):
        if self.active is None:
            return linear.bound.forward_prepared(inp, splits)
        component = self.component
        if component >= 2 or linear is not self.active[component]:
            raise ValueError('Packed linear differs from the active FC binding')
        flags, generation = self.sync.ready_signal(component)
        with torch.autograd.profiler.record_function(f'infiepflow/overlap_gemm/fc{component+1}/packed'):
            out = linear.bound.forward_flags(inp, splits, flags, generation)
        self.component += 1
        if self.verify:
            counts = splits.counts
            reference = self.reference_weights(component, linear.weights, counts)
            expected = [torch.empty_like(out)]
            self.reference_gemm(reference, list(inp.split(counts)), expected, [None] * len(reference),
                                torch.bfloat16, layout='TN', m_splits=counts, single_output=True)
            if not torch.equal(out.view(torch.uint8), expected[0].view(torch.uint8)):
                raise AssertionError('Packed overlap forward is not byte-exact with original TE')
        if component == 0:
            with torch.cuda.nvtx.range('infiepflow/overlap_weight_copy/fc2'):
                self.sync.start_fc2()
        return out


class ForwardOverlap:
    def __init__(self, owner, group):
        from transformer_engine.pytorch.module.grouped_linear import general_grouped_gemm

        self.owner, self.group = owner, group
        self._prepared_invocation = None
        self.schedule_stream = torch.cuda.Stream(device=owner.device)
        self.schedule_inputs_ready = torch.cuda.Event()
        count = owner.arena.slots
        masters = [tuple(zip(*layer.weights)) for layer in owner.layers]
        experts = owner.layers[0].layer.experts
        modules = (experts.linear_fc1, experts.linear_fc2)
        replicas = [tuple(getattr(linear, f'weight{i + count}') for linear in modules) for i in range(count)]
        self.sync = WeightSync(ExpertWeightAddressBook(masters, replicas), group=group)
        owner.gemm.prepare_overlap(count)
        self.adapter = PackedForwardGemmAdapter(general_grouped_gemm, self.sync)
        self.layer_indices = {layer.layer_key: i for i, layer in enumerate(owner.layers)}
        self.layer_linears = {}
        for layer in owner.layers:
            experts = layer.layer.experts
            linears = tuple(linear._infiepflow_packed_linear for linear in (experts.linear_fc1, experts.linear_fc2))
            for component, packed in enumerate(linears):
                if (len(packed.weights) != 2 * count or
                        any(a is not b for a, b in zip(packed.master_weights, layer.weights[component])) or
                        any(weight.data_ptr() != replica[component].data_ptr()
                            for weight, replica in zip(packed.weights[count:], replicas))):
                    raise ValueError('Packed overlap operands differ from registered expert weights')
                packed.forward_override = self.adapter.packed_forward
            self.layer_linears[layer.layer_key] = linears

        output = os.environ.get('OUTPUT')
        if output:
            import torch.distributed as dist
            _, _, _, _, workers, threads = self.sync.native.topology()
            credits = self.sync.scheduler.native.credits_per_rank
            settings = dict(enabled=True, direction='forward', backward='packed', worker='expert_tma_pull',
                            threads=threads, workers=workers, send_credits=credits, recv_credits=credits,
                            gemm_order='slot', verify=self.adapter.verify, ep=group.size(),
                            max_m=owner.config.max_rank_load, ready_mode='flags',
                            copy_order='dispatch_then_copy',
                            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            (Path(output) / f'overlap_rank{dist.get_rank()}.json').write_text(json.dumps(settings, indent=2) + '\n')

    @torch.no_grad()
    def reference_weights(self, frame, component, weights, splits):
        """Compare copied replicas with an independent gather of the masters."""
        import torch.distributed as dist
        count = self.owner.arena.slots
        local = torch.stack([w.detach() for w in weights[:count]])
        gathered = torch.empty((count*self.group.size(), *local.shape[1:]),
                               device=local.device, dtype=local.dtype)
        dist.all_gather_into_tensor(gathered, local, group=self.group)
        mapping = frame.plan.reverse.reshape(self.group.size(), 2*count)
        master_ids = mapping[:, :count].flatten().long()
        assert torch.equal(master_ids.sort().values, torch.arange(len(master_ids), device=local.device))
        logical = gathered.index_select(0, master_ids.argsort())
        replica_ids = mapping[dist.get_rank(self.group), count:].tolist()
        reference = list(weights[:count])
        for slot, expert in enumerate(replica_ids):
            actual = weights[count+slot]
            if splits[count+slot]:
                assert expert >= 0
                expected = logical[expert]
                if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                    raise AssertionError(f'Overlap replica differs from master: FC{component+1} slot={slot} expert={expert}')
                reference.append(expected)
            else:
                reference.append(actual)
        return reference

    def allocate_schedule_storage(self):
        return self.sync.scheduler.allocate()

    def prepare_schedule(self, layer_key, frame, *, out=None):
        caller = torch.cuda.current_stream(self.owner.device)
        self.schedule_inputs_ready.record(caller)
        self.schedule_stream.wait_event(self.schedule_inputs_ready)
        with torch.cuda.stream(self.schedule_stream), torch.autograd.profiler.record_function('infiepflow/overlap_schedule/build'):
            frame.plan.reverse.record_stream(self.schedule_stream)
            frame.plan.slot_counts.record_stream(self.schedule_stream)
            schedule = self.sync.scheduler.prepare(frame.plan.reverse, frame.plan.slot_counts, out=out)
        return PreparedOverlapSchedule(self, layer_key, frame.version, frame.plan, schedule)

    def _copy_schedule(self, layer, frame):
        prepared = frame.overlap_schedule
        if prepared is None:
            raise RuntimeError('Missing pre-dispatch weight schedule')
        return prepared.validate(self, layer.layer_key, self.owner.version, frame.plan)

    def prepare_invocation(self, layer, frame):
        if self._prepared_invocation is not None:
            raise RuntimeError('A prepared weight copy is still waiting for dispatch')
        owner = self.owner
        if frame.version != owner.version:
            raise RuntimeError('Overlap frame crosses optimizer update')
        owner.transport.wait()
        schedule = None
        if not owner.resident.matches(layer.layer_key, frame.version, frame):
            schedule = self._copy_schedule(layer, frame)
            for ddp in owner.ddp:
                ddp.finish_param_sync_for_params(layer.master_parameters)
        self._prepared_invocation = (layer, frame, schedule)

    @contextmanager
    def invocation(self, layer, frame):
        owner = self.owner
        pending = self._prepared_invocation
        if pending is None or pending[0] is not layer or pending[1] is not frame:
            raise RuntimeError('Weight copy requires a matching prepared invocation')
        if frame.version != owner.version:
            raise RuntimeError('Overlap frame crosses optimizer update')
        self._prepared_invocation = None
        schedule = pending[2]
        if schedule is None:
            yield
            return

        # The caller stream already waits for DeepEP dispatch. The copy stream
        # additionally waits for the schedule; master GEMMs can proceed with dispatch alone.
        with torch.cuda.nvtx.range('infiepflow/overlap_weight_copy/fc1'):
            self.sync.begin(self.layer_indices[layer.layer_key], schedule, after_dispatch=True)
        owner.resident.plan = None
        try:
            if self.adapter.verify:
                self.adapter.reference_weights = lambda component, weights, splits: self.reference_weights(
                    frame, component, weights, splits)
            with torch.autograd.profiler.record_function('infiepflow/forward_overlap'), self.adapter.scope(self.layer_linears[layer.layer_key]):
                yield
        finally:
            self.adapter.reference_weights = None
            self.sync.finish()
        owner.resident.mark(layer.layer_key, frame.version, frame)
        layer.counts['forward_copy'] += 1

    def begin_backward(self, layer, frame):
        schedule = self._copy_schedule(layer, frame)
        with torch.cuda.nvtx.range('infiepflow/backward_weight_copy'):
            self.sync.begin(self.layer_indices[layer.layer_key], schedule, backward=True)
        self.owner.resident.plan = None
        for component, linear in enumerate(self.layer_linears[layer.layer_key]):
            linear.backward_weight_ready = self.sync.ready_signal(component)

    def finish_backward(self, layer, frame):
        self.sync.finish()
        for linear in self.layer_linears[layer.layer_key]:
            linear.backward_weight_ready = ()
        self.owner.resident.mark(layer.layer_key, frame.version, frame)

    def before_optimizer(self):
        if self._prepared_invocation is not None:
            raise RuntimeError('Optimizer cannot cross an unconsumed weight copy')
        self.sync.before_master_write()

    def close(self):
        self._prepared_invocation = None
        self.schedule_stream.synchronize()
        for linears in self.layer_linears.values():
            for linear in linears:
                linear.forward_override = None
                linear.backward_weight_ready = ()
        self.sync.close()
