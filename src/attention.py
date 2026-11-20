import math
import torch
def scaled_dot_product_attention(q,k,v, causal = False):
    d = k.shape[-1]
    scores = q  @ k.transpose(-2,-1) / math.sqrt(d)
    if causal:
        sq, sk = scores.shape[-2], scores.shape[-1]
        q_pos = torch.arange(sk-sq, sk, device = scores.device)
        k_pos = torch.arange(sk, device=scores.device)
        future = k_pos > q_pos[:,None]
        scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim = -1)
    return weights @ v