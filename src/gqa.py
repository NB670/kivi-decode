import math
import torch

def grouped_query_attention(q, k, v):
    """
    q: (B, Hq, Sq, D)
    k, v: (B, Hkv, Sk, D), Hq is a multiple of Hkv
    """
    b, hq, sq, d = q.shape
    hkv = k.shape[1]
    groups = hq // hkv
    qg = q.view(b, hkv, groups, sq, d)
    kg = k.unsqueeze(2)  # (B, Hkv, 1, Sk, D), a view, not a copy
    vg = v.unsqueeze(2)
    scores = qg @ kg.transpose(-1, -2) / math.sqrt(d)
    weights = torch.softmax(scores, dim=-1)
    out = weights @ vg
    return out.view(b, hq, sq, d)