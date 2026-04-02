import torch
import torch.nn as nn
import torch.nn.functional as F

from .experts import LSTMEncoder, Expert
from .conf_gate import ConfidenceGate
from .imputer import ModalityMemoryBank, SparseCrossAttention

class ConfSMoE(nn.Module):
    """
    The Complete Confidence-Guided Sparse Mixture-of-Experts Architecture.
    Includes the Two-Stage Imputation Module for missing modalities.
    """
    def __init__(self, text_dim=768, audio_dim=74, vision_dim=47, 
                 hidden_dim=128, num_experts=4, top_k=2, num_classes=2, dropout=0.1):
        super(ConfSMoE, self).__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        
        # --- 1. Imputation Modules ---
        self.memory_bank = ModalityMemoryBank(capacity=200)
        self.sca = SparseCrossAttention(dim=hidden_dim, sparsity_k=4)
        
        # --- 2. Modality Projections (Aligns dimensions for Cross Attention) ---
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        
        # --- 3. Modality-Specific Encoders (LSTMs) ---
        # Note: Input dimension is now 'hidden_dim' because of the projection above
        self.text_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.audio_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.vision_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        
        # --- 4. Fusion Dimension ---
        # 3 modalities * 128 hidden_dim + 3 boolean flags = 387 dimensions
        self.fused_dim = (hidden_dim * 3) + 3
        
        # --- 5. The Confidence-Guided Gate ---
        self.gate = ConfidenceGate(input_dim=self.fused_dim, num_experts=num_experts, top_k=top_k)
        
        # --- 6. The Expert Pool ---
        self.experts = nn.ModuleList([
            Expert(input_dim=self.fused_dim, hidden_dim=hidden_dim, output_dim=num_classes, dropout=dropout)
            for _ in range(num_experts)
        ])

    def forward(self, text, audio, vision, flags):
        batch_size = text.size(0)
        device = text.device
        
        # --- STAGE 1: Update Memory Bank (Training only) ---
        if self.training:
            self.memory_bank.update(text, audio, vision, flags)
            
        # --- STAGE 2: PRE-IMPUTATION (Memory Bank Random Sampling) ---
        for i in range(batch_size):
            if not flags[i, 0]: # Text is missing
                imputed = self.memory_bank.sample_and_mean('text', n_samples=10, device=device)
                if imputed is not None: text[i] = imputed
            if not flags[i, 1]: # Audio is missing
                imputed = self.memory_bank.sample_and_mean('audio', n_samples=10, device=device)
                if imputed is not None: audio[i] = imputed
            if not flags[i, 2]: # Vision is missing
                imputed = self.memory_bank.sample_and_mean('vision', n_samples=10, device=device)
                if imputed is not None: vision[i] = imputed

        # Project 50-timestep sequences to common dimension for Cross Attention
        p_t = self.text_proj(text)
        p_a = self.audio_proj(audio)
        p_v = self.vision_proj(vision)
        
        # --- STAGE 3: POST-IMPUTATION (Sparse Cross Attention Refinement) ---
        for i in range(batch_size):
            available = []
            if flags[i, 0]: available.append(p_t[i:i+1])
            if flags[i, 1]: available.append(p_a[i:i+1])
            if flags[i, 2]: available.append(p_v[i:i+1])
            
            # If at least 1 sensor works, but not all of them (meaning something is missing)
            if len(available) > 0 and len(available) < 3:
                # Concat available modalities to act as Keys/Values
                kv_mods = torch.cat(available, dim=1) 
                
                # Refine the random pre-imputed guess using SCA
                if not flags[i, 0]: p_t[i:i+1] = self.sca(p_t[i:i+1], kv_mods)
                if not flags[i, 1]: p_a[i:i+1] = self.sca(p_a[i:i+1], kv_mods)
                if not flags[i, 2]: p_v[i:i+1] = self.sca(p_v[i:i+1], kv_mods)

        # --- STAGE 4: Temporal Feature Extraction ---
        # The LSTMs process the refined 50-timestep sequences into flat 128-dim vectors
        h_t = self.text_enc(p_t)
        h_a = self.audio_enc(p_a)
        h_v = self.vision_enc(p_v)
        
        # --- STAGE 5: Dense Fusion & Confidence Gating ---
        h_fused = torch.cat([h_t, h_a, h_v, flags.float()], dim=1)
        topk_weights, topk_idx, conf_scores, expert_mask = self.gate(h_fused)
        
        # --- STAGE 6: Sparse Conditional Computation ---
        out = torch.zeros(batch_size, self.experts[0].net[-1].out_features, device=device)
        
        flat_fused = h_fused.unsqueeze(1).repeat(1, self.top_k, 1).reshape(batch_size * self.top_k, -1)
        flat_idx = topk_idx.reshape(-1)
        flat_weights = topk_weights.reshape(-1, 1)

        expert_out = torch.empty(batch_size * self.top_k, out.size(1), device=device)
        
        for i in range(self.num_experts):
            mask = (flat_idx == i)
            if mask.any():
                expert_out[mask] = self.experts[i](flat_fused[mask])
                
        weighted = expert_out * flat_weights
        weighted = weighted.view(batch_size, self.top_k, -1)
        out = weighted.sum(dim=1)
        
        # --- STAGE 7: Load Balancing Loss (Auxiliary) ---
        importance = conf_scores.mean(dim=0)
        load = expert_mask.sum(dim=(0, 1)) / (batch_size * self.top_k)
        aux_loss = self.num_experts * torch.sum(importance * load)
        
        return out, aux_loss