import torch
import torch.nn as nn
import torch.nn.functional as F

from .experts import LSTMEncoder, Expert
from .conf_gate import ConfidenceGate
from .proto_imputer import GlobalPrototypeBank, SparseCrossAttention

class ProtoMoE(nn.Module):
    """
    Uncompromised Proto-MoE Architecture.
    Includes Semantic Prototypes, Soft Blending, and Latent Orthogonality Regularization.
    """
    def __init__(self, text_dim=768, audio_dim=5, vision_dim=20, 
                 hidden_dim=128, num_experts=4, top_k=2, num_classes=2, dropout=0.1):
        super(ProtoMoE, self).__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        self.prototype_bank = GlobalPrototypeBank(
            num_classes=num_classes, seq_len=50, 
            text_dim=text_dim, audio_dim=audio_dim, vision_dim=vision_dim,
            temperature=0.1 # Soft blending sharpness
        )
        self.sca = SparseCrossAttention(dim=hidden_dim, sparsity_b=4)
        
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        
        self.text_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.audio_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.vision_enc = LSTMEncoder(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        
        self.fused_dim = (hidden_dim * 3) + 3
        self.gate = ConfidenceGate(input_dim=self.fused_dim, num_experts=num_experts, top_k=top_k)
        
        self.experts = nn.ModuleList([
            Expert(input_dim=self.fused_dim, hidden_dim=hidden_dim, output_dim=num_classes, dropout=dropout)
            for _ in range(num_experts)
        ])

    def get_prototype_orthogonality_loss(self):
        """
        Calculates L_proto: Penalizes prototypes if they become too similar to each other.
        Forces the latent space to maintain strict boundaries between classes.
        """
        if self.num_classes < 2: return 0.0
        
        ortho_loss = 0.0
        # Calculate pairwise cosine similarity between all class prototypes
        # (For binary classification, this just compares Class 0 vs Class 1)
        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                # Temporally pool before comparison
                t_sim = F.cosine_similarity(self.prototype_bank.text_proto[i].mean(dim=0), 
                                            self.prototype_bank.text_proto[j].mean(dim=0), dim=0)
                a_sim = F.cosine_similarity(self.prototype_bank.audio_proto[i].mean(dim=0), 
                                            self.prototype_bank.audio_proto[j].mean(dim=0), dim=0)
                v_sim = F.cosine_similarity(self.prototype_bank.vision_proto[i].mean(dim=0), 
                                            self.prototype_bank.vision_proto[j].mean(dim=0), dim=0)
                
                # We want similarity to be 0 or negative (Orthogonal/Opposite)
                # If they are similar (positive), we add it to the penalty loss
                ortho_loss += torch.relu(t_sim) + torch.relu(a_sim) + torch.relu(v_sim)
                
        return ortho_loss / 3.0 # Average across the 3 modalities

    def forward(self, text, audio, vision, flags, labels=None):
        batch_size = text.size(0)
        device = text.device
        
        text_imp_list, audio_imp_list, vision_imp_list = [], [], []
        
        if self.training and labels is not None:
            self.prototype_bank.update(text, audio, vision, flags, labels)
            
        for i in range(batch_size):
            target_label = labels[i].item() if labels is not None else None
            
            t_val = text[i]
            a_val = audio[i]
            v_val = vision[i]
            
            if not flags[i, 0]: 
                t_val = self.prototype_bank.fetch('text', text[i], audio[i], vision[i], flags[i], target_label)
            if not flags[i, 1]: 
                a_val = self.prototype_bank.fetch('audio', text[i], audio[i], vision[i], flags[i], target_label)
            if not flags[i, 2]: 
                v_val = self.prototype_bank.fetch('vision', text[i], audio[i], vision[i], flags[i], target_label)
                
            text_imp_list.append(t_val)
            audio_imp_list.append(a_val)
            vision_imp_list.append(v_val)

        text_imp = torch.stack(text_imp_list)
        audio_imp = torch.stack(audio_imp_list)
        vision_imp = torch.stack(vision_imp_list)

        p_t = self.text_proj(text_imp)
        p_a = self.audio_proj(audio_imp)
        p_v = self.vision_proj(vision_imp)
        
        p_t_final, p_a_final, p_v_final = [], [], []
        
        for i in range(batch_size):
            available = []
            if flags[i, 0]: available.append(p_t[i:i+1])
            if flags[i, 1]: available.append(p_a[i:i+1])
            if flags[i, 2]: available.append(p_v[i:i+1])
            
            t_ref, a_ref, v_ref = p_t[i:i+1], p_a[i:i+1], p_v[i:i+1]
            
            if len(available) > 0 and len(available) < 3:
                if not flags[i, 0]: t_ref = self.sca(t_ref, available)
                if not flags[i, 1]: a_ref = self.sca(a_ref, available)
                if not flags[i, 2]: v_ref = self.sca(v_ref, available)
                
            p_t_final.append(t_ref)
            p_a_final.append(a_ref)
            p_v_final.append(v_ref)

        p_t = torch.cat(p_t_final, dim=0)
        p_a = torch.cat(p_a_final, dim=0)
        p_v = torch.cat(p_v_final, dim=0)

        h_t = self.text_enc(p_t)
        h_a = self.audio_enc(p_a)
        h_v = self.vision_enc(p_v)
        
        h_fused = torch.cat([h_t, h_a, h_v, flags.float()], dim=1)
        topk_weights, topk_idx, conf_scores, expert_mask = self.gate(h_fused)
        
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
        
        # Calculate Load Balancing Loss
        importance = conf_scores.mean(dim=0)
        load = expert_mask.sum(dim=(0, 1)) / (batch_size * self.top_k)
        aux_loss = self.num_experts * torch.sum(importance * load)
        
        # ADD PROTOTYPE ORTHOGONALITY LOSS
        proto_loss = self.get_prototype_orthogonality_loss()
        
        # Return both auxiliary losses to the training loop
        total_aux_loss = aux_loss + (0.5 * proto_loss) # Alpha weight for Ortho loss
        
        return out, total_aux_loss