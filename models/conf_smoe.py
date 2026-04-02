import torch
import torch.nn as nn
import torch.nn.functional as F

# Import our previously built modules using relative imports
from .experts import LSTMEncoder, Expert
from .conf_gate import ConfidenceGate

class ConfSMoE(nn.Module):
    """
    The Complete Confidence-Guided Sparse Mixture-of-Experts Architecture.
    Matches the official Conf-SMoE paper's multimodal processing pipeline.
    """
    def __init__(self, text_dim=768, audio_dim=74, vision_dim=47, 
                 hidden_dim=128, num_experts=8, top_k=2, num_classes=2, dropout=0.2):
        super(ConfSMoE, self).__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k

        # 1. Modality-specific Encoders (LSTMs for CMU-MOSI sequences)
        self.text_encoder = LSTMEncoder(input_dim=text_dim, hidden_dim=hidden_dim)
        self.audio_encoder = LSTMEncoder(input_dim=audio_dim, hidden_dim=hidden_dim)
        self.vision_encoder = LSTMEncoder(input_dim=vision_dim, hidden_dim=hidden_dim)
        
        # 2. Fusion Dimensions: 
        # 3 modalities * 128 hidden_dim each + 3 boolean flags = 384 + 3 = 387 input to the Expert
        self.fused_dim = (hidden_dim * 3) + 3  # 384 for the fused representation of the three modalities
        
        # 3. Confidence Guided Gate to determine which modalities are present and how much to trust them
        self.gate = ConfidenceGate(input_dim=self.fused_dim, num_experts=self.num_experts, top_k=self.top_k)
        
        # 4. Mixture of Experts (FFN-based) - We will have one expert per modality combination
        self.experts = nn.ModuleList([
            Expert(input_dim=self.fused_dim, 
                   hidden_dim=hidden_dim, 
                   output_dim=num_classes, 
                   dropout=dropout)
            for _ in range(num_experts)
        ])
        
    def forward(self, text, audio, vision, flags):
        batch_size = text.size(0)

        # --- Stage 1: Feature Extraction and Modality Encoding ---
        # The LSTMs process the 50-timestep sequences into flat 128-dim vectors
        h_t = self.text_encoder(text)    # (batch_size, hidden_dim)
        h_a = self.audio_encoder(audio)   # (batch_size, hidden_dim)
        h_v = self.vision_encoder(vision) # (batch_size, hidden_dim)
        
        # Explicitly zero out features if the flag says the modality is missing.
        # This guarantees mathematically that corrupted/dropped sensors contribute exactly 0.0
        h_t = h_t * flags[:, 0].unsqueeze(1).float()  # Zero out text features if text is missing
        h_a = h_a * flags[:, 1].unsqueeze(1).float()  # Zero out audio features if audio is missing
        h_v = h_v * flags[:, 2].unsqueeze(1).float()  # Zero out vision features if vision is missing

        # --- Stage 2: Dense Fusion ---
        # Concatenate the encoded features AND the explicit boolean flags.
        # Giving the gate the boolean flags helps it immediately learn which sensors are dead.
        h_fused = torch.cat([h_t, h_a, h_v, flags.float()], dim=1)

        # --- Stage 3: Confidence-Guided Gating ---
        # Instead of collapsing under missing data, the gate outputs independent Sigmoid scores
        topk_weights, topk_idx, conf_scores, expert_mask = self.gate(h_fused)
        
        # --- Stage 4: ESparse Conditional Computation ---
        # We only pass data through the top-K chosen experts to save computational power.
        out = torch.zeros(batch_size, self.experts[0].net[-1].out_features).to(text.device)  # Initialize output tensor

        # Flatten tensors to process the batch efficiently without complex for-loops
        flat_fused = h_fused.unsqueeze(1).repeat(1, self.top_k, 1).reshape(batch_size * self.top_k, -1)  # (batch_size * top_k, fused_dim)

        flat_idx = topk_idx.reshape(-1)  # (batch_size * top_k)
        flat_weights = topk_weights.reshape(-1,1)  # (batch_size * top_k)

        expert_out = torch.empty(batch_size * self.top_k, out.size(1)).to(text.device)  # (batch_size * top_k, num_classes)

        # Route the data ONLY to the selected experts by the Confidence Gate
        for i in range(self.num_experts):
            mask = (flat_idx == i)  # (batch_size * top_k) boolean mask for expert i
            if mask.any():
                expert_out[mask] = self.experts[i](flat_fused[mask])

        # Scale the expert outputs by their normalized confidence weights and sum them up
        weighted = expert_out * flat_weights  # (batch_size * top_k, num_classes)
        weighted = weighted.view(batch_size, self.top_k, -1)    # (batch_size, top_k, num_classes)
        out = weighted.sum(dim=1)  # (batch_size, num_classes)

        # --- Stage 5: Load Balancing Loss (Auxiliary) ---
        # We must penalize the network if it tries to route everything to just 1 expert.
        # Importance: The mean confidence score for each expert across the batch
        importance = conf_scores.mean(dim=0)  # (num_experts,)

        # Load: The actual fraction of tokens assigned to each expert
        load = expert_mask.sum(dim=(0,1)) / (batch_size * self.top_k)  # (num_experts, 1)

        # Standard MoE Cofficient of Variation Loss to encourage balanced expert usage
        aux_loss = torch.sum(importance * load) * self.num_experts  # Scale by num_experts for normalization

        # Return the final classification logits and the auxiliary loss
        return out, aux_loss