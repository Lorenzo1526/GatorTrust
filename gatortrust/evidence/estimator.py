"""Deterministic candidate construction and sparse neighbor ranking."""

import numpy as np
import torch
import torch.nn.functional as F

from ..core.graphs import canonical, lookup


@torch.no_grad()
def private_view(teacher, inputs, modality, dropout=0.0, seed=0):
    if teacher.training:
        raise ValueError("Teacher must be in eval mode")
    return teacher.relation_view(inputs, modality, dropout, seed)


@torch.no_grad()
def cosine_candidates(hidden, k, chunk_size):
    """Exact cosine neighbors, bounded block-by-N workspace; ties by node ID."""
    hidden = F.normalize(hidden.detach().cpu(), dim=1)
    n = hidden.shape[0]
    k = min(k, n - 1)
    chunk_size = min(chunk_size, max(1, n - 1))
    sources, targets = [], []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        scores = hidden[start:stop] @ hidden.T
        scores[torch.arange(stop - start), torch.arange(start, stop)] = -torch.inf
        selected = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
        sources.append(torch.arange(start, stop).repeat_interleave(k))
        targets.append(selected.flatten())
    return canonical(torch.stack((torch.cat(sources), torch.cat(targets))), n)


def build_candidates(inputs, deterministic, config, *, skip_cosine=()):
    if len(inputs.modalities) > 30:
        raise ValueError("Source bitmask supports at most 30 modalities")
    n, m = inputs.n, len(inputs.modalities)
    k = config.k_pool or max(2 * config.k_select, config.k_select + 8)
    sources = [(inputs.graph_sp.cpu(), 1)]
    sources += [
        (inputs.graph_mol[name].cpu(), 1 << (i + 1)) for i, name in enumerate(inputs.modalities)
    ]
    sources += [
        (cosine_candidates(deterministic[name], k, config.chunk_size), 1 << (m + i + 1))
        for i, name in enumerate(inputs.modalities)
        if name not in skip_cosine
    ]
    edges = canonical(torch.cat([g for g, _ in sources], dim=1), n)
    flags = torch.zeros(edges.shape[1], dtype=torch.long)
    for graph, flag in sources:
        idx = lookup(edges, canonical(graph, n), n)
        flags[idx] |= flag
    return edges, flags


def selection_and_margin(hidden, pairs, n, k, epsilon):
    """Sparse OR-top-k selection. Both endpoint cutoffs must be defined."""
    values = hidden.detach().cpu().double().numpy()
    norms = np.linalg.norm(values, axis=1)
    values = values / np.maximum(norms[:, None], epsilon)
    a, b = pairs.numpy()
    similarity = (values[a] * values[b]).sum(axis=1)
    nodes, neighbors = np.concatenate((a, b)), np.concatenate((b, a))
    sims = np.concatenate((similarity, similarity))
    order = np.lexsort((neighbors, -sims, nodes))
    degree = np.bincount(nodes, minlength=n)
    start = np.cumsum(degree) - degree
    ranked_position = np.arange(len(nodes)) - np.repeat(start, degree)
    selected = np.zeros(len(nodes), dtype=bool)
    selected[order] = ranked_position < k
    valid_node = (degree > k) & (norms > epsilon)
    cutoff = np.full(n, np.nan)
    good = np.flatnonzero(valid_node)
    cutoff[good] = sims[order[start[good] + k - 1]]
    valid = valid_node[a] & valid_node[b]
    margin = np.zeros(len(a))
    margin[valid] = similarity[valid] - np.minimum(cutoff[a[valid]], cutoff[b[valid]])
    return selected[: len(a)] | selected[len(a) :], margin, valid


def incident_mean(pairs, value, valid, n):
    nodes = pairs.flatten()
    values = value.masked_fill(~valid, 0).repeat(2)
    count = torch.zeros(n).index_add_(0, nodes, valid.float().repeat(2))
    total = torch.zeros(n).index_add_(0, nodes, values.float())
    return total / count.clamp_min(1), count > 0
