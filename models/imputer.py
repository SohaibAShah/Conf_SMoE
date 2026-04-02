import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class ModalityMemoryBank:
    """
    Maintains a rolling buffer of valid modality sequences.
    Used for Conf-SMoE's 'Pre-Imputation' (Equation 6 in the paper).
    """
    def __init__(self, capacity=200):
        self.capacity = capacity
        self.bank = {'text': [], 'audio': [], 'vision': []}
        
    def update(self, text, audio, vision, flags):
        batch_size = text.size(0)
        for i in range(batch_size):
            if flags[i, 0]:
                self.bank['text'].append(text[i].detach().cpu())
                if len(self.bank['text']) > self.capacity: self.bank['text'].pop(0)
            if flags[i, 1]:
                self.bank['audio'].append(audio[i].detach().cpu())
                if len(self.bank['audio']) > self.capacity: self.bank['audio'].pop(0)
            if flags[i, 2]:
                self.bank['vision'].append(vision[i].detach().cpu())
                if len(self.bank['vision']) > self.capacity: self.bank['vision'].pop(0)

    def sample_and_mean(self, mod_name, n_samples=10, device='cpu'):
        pool = self.bank[mod_name]
        if len(pool) < n_samples:
            return None
            
        sampled = random.sample(pool, n_samples)
        mean_tensor = torch.stack(sampled).mean(dim=0)
        return mean_tensor.to(device)


class SparseCrossAttention(nn.Module):
    """
    Exact mathematical replication of Conf-SMoE Post-Imputation.
    Implements Equations 7 and 8 using raw tensor operations.
    """
    def __init__(self, dim, num_modalities=3, sparsity_b=4):
        super().__init__()
        self.dim = dim
        self.num_modalities = num_modalities
        self.sparsity_b = sparsity_b

        # Constraint: W_q, W_k, W_v are shared between all modalities
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)

        self.norm = nn.LayerNorm(dim)

    def forward(self, M_m_star, list_M_a_star):
        """
        M_m_star: The pre-imputed missing modality (Query) -> Shape: (Batch, Seq_s, Dim)
        list_M_a_star: A Python list of the surviving modalities (Keys/Values).
                       We process them individually and sum them, as per Eq 8.
        """
        batch_size, seq_s, d = M_m_star.size()
        
        # Calculate Q = W_q * M_m_star
        Q = self.W_q(M_m_star) # Shape: (Batch, seq_s, d)

        # Mathematical definition of T from the paper: T = s(|M|-1) / B
        T = int((seq_s * (self.num_modalities - 1)) / self.sparsity_b)
        T = max(1, T) # Ensure we keep at least 1 token
        
        # This will hold the \sum (A*V) term from Equation 8
        sum_A_star_V = torch.zeros_like(M_m_star)

        # "When multiple available modality M_a* are presented... 
        # we compute their contributions individually and sum them"
        for M_a_star in list_M_a_star:
            # Calculate K and V
            K = self.W_k(M_a_star) # Shape: (Batch, seq_k, d)
            V = self.W_v(M_a_star) # Shape: (Batch, seq_k, d)

            # --- Equation 7 ---
            # 1. QK^T / sqrt(d)
            # bmm is batch matrix multiplication. K.transpose swaps the seq and dim axes.
            scores = torch.bmm(Q, K.transpose(1, 2)) / (self.dim ** 0.5)

            # 2. softmax(...)
            attn = F.softmax(scores, dim=-1)

            # 3. Create Binary Mask M
            # Retain only the Top-T entry based on the rank of attention score
            top_values, top_indices = torch.topk(attn, T, dim=-1)
            M = torch.zeros_like(attn).scatter_(-1, top_indices, 1.0)

            # 4. A* = M \odot softmax(QK^T / sqrt(d))
            A_star = M * attn

            # --- Inner term of Equation 8 ---
            # Multiply sparse attention weights by Value: A*V
            A_star_V = torch.bmm(A_star, V)

            # Sum the contribution of this specific available modality
            sum_A_star_V += A_star_V

        # --- Equation 8 ---
        # M_m* = LayerNorm(M_m* + \sum A*V)
        refined_mod = self.norm(M_m_star + sum_A_star_V)

        return refined_mod