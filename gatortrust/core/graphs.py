from __future__ import annotations

import torch


def pair_ids(edges, n):
    low, high = edges.amin(dim=0), edges.amax(dim=0)
    return low * n + high


def canonical(edges, n):
    ids = torch.unique(pair_ids(edges, n), sorted=True)
    ids = ids[ids.div(n, rounding_mode="floor") != ids.remainder(n)]
    return torch.stack((ids.div(n, rounding_mode="floor"), ids.remainder(n)))


def directed(pairs):
    return torch.cat((pairs, pairs.flip(0)), dim=1)


def intersection(graphs, n):
    ids = torch.unique(pair_ids(graphs[0], n))
    for graph in graphs[1:]:
        other = torch.unique(pair_ids(graph, n))
        ids = ids[torch.isin(ids, other)]
    return directed(torch.stack((ids.div(n, rounding_mode="floor"), ids.remainder(n))))


def lookup(pool, query, n):
    """Map directed message edges to sorted canonical evidence IDs, fail on gaps."""
    ids = pair_ids(pool, n)
    wanted = pair_ids(query, n)
    positions = torch.searchsorted(ids, wanted)
    if wanted.numel() and (
        positions.max() >= ids.numel() or not torch.equal(ids[positions], wanted)
    ):
        raise ValueError("Propagation edge missing from evidence candidate pool")
    return positions
