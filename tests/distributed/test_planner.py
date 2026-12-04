"""Check the planner with torchrun --standalone --nproc-per-node=8.

Pass --benchmark to report endpoint scores, per-rank loads and latency.
"""
import argparse
import json

import torch
import torch.distributed as dist

from benchmark_utils import QWEN3_EXPERTS, QWEN3_TOPK, ep_group, measure_latency
from infiepflow.planner import Planner, PlannerConfig, SavedPlan


def logical_routes(config, rank, kind, device):
    tokens, experts, topk = config.tokens, config.experts, config.topk
    if kind == 'balanced':
        return (torch.arange(tokens * topk, device=device).reshape(tokens, topk) + rank * topk) % experts
    if kind == 'collapsed':
        return torch.arange(topk, device=device).repeat(tokens, 1)
    generator = torch.Generator(device=device).manual_seed(1709 + rank)
    scores = torch.rand((tokens, experts), generator=generator, device=device)
    if kind == 'skewed':
        scores = -torch.log(-torch.log(scores.clamp(1e-6, 1 - 1e-6)))
        scores -= 0.8 * torch.arange(1, experts + 1, device=device).float().log()
    return scores.topk(topk, dim=1).indices.contiguous()


def check_statistics(planner, logical):
    config, workspace = planner.config, planner.workspace
    experts = config.experts
    flat = logical.flatten()
    counts = flat.bincount(minlength=experts)
    gathered = torch.empty((config.ranks, experts), dtype=torch.int32, device=logical.device)
    dist.all_gather_into_tensor(gathered.flatten(), counts.int())
    torch.testing.assert_close(workspace.counts, gathered, rtol=0, atol=0)

    left, right = torch.triu_indices(config.topk, config.topk, offset=1, device=logical.device)
    pair_ids = logical[:, left] * experts + logical[:, right]
    pairs = pair_ids.flatten().bincount(minlength=experts * experts).reshape(experts, experts)
    pairs = (pairs + pairs.T).int()
    dist.all_reduce(pairs)
    torch.testing.assert_close(workspace.pair_counts, pairs, rtol=0, atol=0)

    starts = counts.cumsum(0) - counts
    starts = starts.repeat_interleave(counts, output_size=flat.numel())
    order = torch.empty_like(flat, dtype=torch.int32)
    order[flat.argsort(stable=True)] = (torch.arange(flat.numel(), device=flat.device) - starts).int()
    torch.testing.assert_close(workspace.order.flatten(), order, rtol=0, atol=0)


def rank_endpoints(destinations, ranks):
    device = destinations.device
    peers = torch.arange(ranks, device=device)
    # Each token is sent only once to each remote destination that it touches.
    remote_tokens = (destinations.unsqueeze(-1) == peers).any(dim=1).sum(dim=0, dtype=torch.int32)
    source = dist.get_rank()
    remote_tokens[source] = 0
    endpoints = torch.zeros(5 * ranks, dtype=torch.int32, device=device)
    endpoints[:ranks] = destinations.flatten().bincount(minlength=ranks).int()
    endpoints[3 * ranks + source] = remote_tokens.sum()
    endpoints[4 * ranks:] = remote_tokens
    dist.all_reduce(endpoints)
    return endpoints


def check_plan(planner, logical, plan):
    config = planner.config
    ranks, experts, masters = config.ranks, config.experts, config.replica_slots
    assert torch.equal(plan.logical, logical)
    assert ((plan.physical >= 0) & (plan.physical < 2 * experts)).all()
    assert ((plan.reverse >= -1) & (plan.reverse < experts)).all()
    assert torch.equal(plan.reverse[plan.physical].long(), logical)
    placement = plan.reverse.view(ranks, 2 * masters)
    master_ids = torch.arange(experts, dtype=torch.int32, device=logical.device).view(ranks, masters)
    assert torch.equal(placement[:, :masters], master_ids)
    for row in placement:
        live = row[row >= 0]
        assert live.unique().numel() == live.numel()

    metadata = torch.cat((plan.reverse, plan.selected))
    rank_zero = metadata.clone()
    dist.broadcast(rank_zero, src=0)
    assert torch.equal(metadata, rank_zero), 'EP ranks disagree on the selected placement'

    slot_counts = plan.physical.flatten().bincount(minlength=2 * experts).int()
    endpoints = rank_endpoints(plan.physical // (2 * masters), ranks)
    dist.all_reduce(slot_counts)
    assert torch.equal(plan.slot_counts, slot_counts)
    assert torch.equal(plan.endpoints, endpoints)
    assert endpoints[:ranks].max().item() <= config.max_rank_load

    candidates = planner.workspace.candidate_endpoints
    feasible = (planner.workspace.status == 1) & (candidates[:, :ranks] <= config.max_rank_load).all(dim=1)
    assert feasible.any()
    scores = candidates[:, 3 * ranks:].amax(dim=1)
    winner = scores.masked_fill(~feasible, torch.iinfo(scores.dtype).max).argmin().item()
    assert plan.selected.item() == winner, 'The best compute-feasible candidate did not win'
    assert torch.equal(endpoints[:ranks], candidates[winner, :ranks]), 'Repair changed rank compute'
    assert endpoints[3 * ranks:].max().item() <= scores[winner].item(), 'Repair increased communication cost'


def summarize_endpoints(endpoints, ranks):
    loads, _, _, sends, receives = endpoints.view(5, ranks).tolist()
    return dict(rank_loads=loads, send_tokens=sends, recv_tokens=receives,
                communication_score=max(max(sends), max(receives)))


def benchmark_case(planner, logical, plan, routing):
    config = planner.config
    ranks = config.ranks
    baseline = rank_endpoints(logical // config.replica_slots, ranks)
    candidate = plan.selected.item()
    before_repair = summarize_endpoints(planner.workspace.candidate_endpoints[candidate], ranks)
    out = SavedPlan.allocate(config, planner.device)
    latency = measure_latency(lambda: planner(logical, out=out), planner.group, planner.device)
    if planner.group.rank() == 0:
        print(json.dumps(dict(operator='planner', ep=ranks, experts=config.experts, topk=config.topk,
                              tokens_per_rank=config.tokens, routing=routing, rank_load_cap=config.max_rank_load,
                              selected_candidate=candidate, master_only=summarize_endpoints(baseline, ranks),
                              before_repair=before_repair, planned=summarize_endpoints(plan.endpoints, ranks),
                              latency=latency)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--tokens', type=int, default=16384, help='Per-rank tokens for the benchmark cases')
    args = parser.parse_args()
    with ep_group() as (group, device):
        if args.benchmark:
            cases = [(QWEN3_EXPERTS, QWEN3_TOPK, args.tokens, kind) for kind in ('balanced', 'uniform', 'skewed')]
            cases.append((64, 6, args.tokens, 'uniform'))
        else:
            cases = [(64, 6, 257, 'balanced'), (128, 8, 4097, 'uniform'), (256, 8, 257, 'skewed'),
                     (288, 8, 257, 'skewed'), (128, 1, 257, 'collapsed')]
        for experts, topk, tokens, kind in cases:
            config = PlannerConfig(ranks=group.size(), experts=experts, topk=topk, tokens=tokens)
            planner = Planner(config, group, device)
            try:
                logical = logical_routes(config, group.rank(), kind, device)
                plan = planner(logical)
                check_statistics(planner, logical)
                check_plan(planner, logical, plan)
                if args.benchmark:
                    benchmark_case(planner, logical, plan, kind)
                else:
                    replay = planner(logical)
                    for field in ('physical', 'reverse', 'selected', 'endpoints', 'slot_counts'):
                        assert torch.equal(getattr(plan, field), getattr(replay, field)), field
            finally:
                planner.close()
        if group.rank() == 0:
            print(f'Planner passed {len(cases)} EP{group.size()} cases')


if __name__ == '__main__':
    main()
