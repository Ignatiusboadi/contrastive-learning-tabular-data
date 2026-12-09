from itertools import combinations

import torch
import torch.nn.functional as F


def corrupt(x, kind, p, sigma, strategy):
    if kind == 'none' or p == 0:
        return x
    n, d = x.shape
    if strategy == 'rf':
        mask = torch.rand_like(x) < p
    elif strategy == 'rc':
        mask = (torch.rand(d, device=x.device) < p).expand_as(x)
    else:
        width = round(p * d)
        start = torch.randint(d - width + 1, (), device=x.device)
        cols = torch.arange(d, device=x.device)
        mask = ((cols >= start) & (cols < start + width)).expand_as(x)
    if kind == 'gaussian':
        replacement = x + sigma * torch.randn_like(x)
    elif kind == 'zero':
        replacement = torch.zeros_like(x)
    else:
        rows = torch.randint(n, (n, d), device=x.device)
        replacement = x[rows, torch.arange(d, device=x.device)]
    return torch.where(mask, replacement, x)


def objective(model, x, a, training):
    views = model.views(x)
    if training:
        views = torch.stack([corrupt(v, a.noise, a.noise_rate, a.noise_std,
            a.noise_strategy) for v in views])
    h = model.encoder(views)
    rec = F.mse_loss(model.decoder(h), x.unsqueeze(0).expand(h.shape[0], -1,
        -1))
    cl = x.new_zeros(())
    dl = x.new_zeros(())
    if a.contrastive or a.distance:
        pairs = list(combinations(model.project(h), 2))
        for u, v in pairs:
            if a.distance:
                dl = dl + F.mse_loss(u, v) / len(pairs)
            if a.contrastive:
                logits = F.normalize(u, dim=1) @ F.normalize(v,
                    dim=1).T / a.temperature
                labels = torch.arange(len(u), device=x.device)
                cl = cl + (F.cross_entropy(logits, labels) + F.cross_entropy(
                    logits.T, labels)) / (2 * len(pairs))
    return (rec + a.contrastive_weight * cl + a.distance_weight * dl, {
        'reconstruction': rec, 'contrastive': cl, 'distance': dl})
