import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class GlobalPrototypeBank(nn.Module):
    """
    Uncompromised Proto-MoE Core.
    Implements Temporal Pooling Similarity and Temperature-Scaled Soft Blending.
    """
    def __init__(self, num_classes=2, seq_len=50, text_dim=768, audio_dim=5, vision_dim=20, momentum=0.9, temperature=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.temperature = temperature # Controls the sharpness of the soft blending
        
        self.register_buffer('text_proto', torch.zeros(num_classes, seq_len, text_dim))
        self.register_buffer('audio_proto', torch.zeros(num_classes, seq_len, audio_dim))
        self.register_buffer('vision_proto', torch.zeros(num_classes, seq_len, vision_dim))
        
        self.initialized_text = {i: False for i in range(num_classes)}
        self.initialized_audio = {i: False for i in range(num_classes)}
        self.initialized_vision = {i: False for i in range(num_classes)}

    def update(self, text, audio, vision, flags, labels):
        batch_size = text.size(0)
        for i in range(batch_size):
            y = max(0, min(int(labels[i].item()), self.num_classes - 1))
            
            if flags[i, 0]:
                if not self.initialized_text[y]:
                    self.text_proto[y] = text[i].detach().clone()
                    self.initialized_text[y] = True
                else:
                    self.text_proto[y] = self.momentum * self.text_proto[y] + (1 - self.momentum) * text[i].detach()
                    
            if flags[i, 1]:
                if not self.initialized_audio[y]:
                    self.audio_proto[y] = audio[i].detach().clone()
                    self.initialized_audio[y] = True
                else:
                    self.audio_proto[y] = self.momentum * self.audio_proto[y] + (1 - self.momentum) * audio[i].detach()
                    
            if flags[i, 2]:
                if not self.initialized_vision[y]:
                    self.vision_proto[y] = vision[i].detach().clone()
                    self.initialized_vision[y] = True
                else:
                    self.vision_proto[y] = self.momentum * self.vision_proto[y] + (1 - self.momentum) * vision[i].detach()

    def fetch(self, mod_name, current_text, current_audio, current_vision, flags, target_label=None):
        device = current_text.device if current_text is not None else 'cpu'
        
        # Select the target prototype memory block
        if mod_name == 'text': memory = self.text_proto.to(device)
        elif mod_name == 'audio': memory = self.audio_proto.to(device)
        elif mod_name == 'vision': memory = self.vision_proto.to(device)
        
        # 1. HARD FETCHING (Training: We know the exact class)
        if target_label is not None:
            guessed_class = max(0, min(int(target_label), self.num_classes - 1))
            return memory[guessed_class].clone()
            
        # 2. SOFT BLENDING (Inference: We don't know the class, we must guess safely)
        sim_scores = torch.zeros(self.num_classes, device=device)
        valid_sensors = 0
        
        # Temporal Pooling (Extracting the semantic feature, ignoring temporal shift)
        if flags[0] and mod_name != 'text':
            t_pool_curr = current_text.mean(dim=0).unsqueeze(0) # (1, Dim)
            t_pool_proto = self.text_proto.to(device).mean(dim=1) # (Num_Classes, Dim)
            sim_scores += F.cosine_similarity(t_pool_curr, t_pool_proto, dim=1)
            valid_sensors += 1
            
        if flags[1] and mod_name != 'audio':
            a_pool_curr = current_audio.mean(dim=0).unsqueeze(0)
            a_pool_proto = self.audio_proto.to(device).mean(dim=1)
            sim_scores += F.cosine_similarity(a_pool_curr, a_pool_proto, dim=1)
            valid_sensors += 1
            
        if flags[2] and mod_name != 'vision':
            v_pool_curr = current_vision.mean(dim=0).unsqueeze(0)
            v_pool_proto = self.vision_proto.to(device).mean(dim=1)
            sim_scores += F.cosine_similarity(v_pool_curr, v_pool_proto, dim=1)
            valid_sensors += 1
            
        if valid_sensors > 0:
            # Average the similarities
            sim_scores = sim_scores / valid_sensors
            # Temperature-Scaled Softmax (Creates blending weights, e.g., [0.7, 0.3])
            blend_weights = F.softmax(sim_scores / self.temperature, dim=0)
            
            # Mathematically multiply the prototype matrices by the blend weights and sum them
            # Reshape weights to (Num_Classes, 1, 1) for broadcasting over (Seq, Dim)
            blended_prototype = (memory * blend_weights.view(-1, 1, 1)).sum(dim=0)
            return blended_prototype.clone()
        else:
            # Extreme fallback if ALL sensors are dead
            return memory.mean(dim=0).clone()


class SparseCrossAttention(nn.Module):
    # (Remains mathematically exact to Conf-SMoE)
    def __init__(self, dim, num_modalities=3, sparsity_b=4):
        super().__init__()
        self.dim = dim
        self.num_modalities = num_modalities
        self.sparsity_b = sparsity_b

        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, M_m_star, list_M_a_star):
        batch_size, seq_s, d = M_m_star.size()
        Q = self.W_q(M_m_star)
        
        T = int((seq_s * (self.num_modalities - 1)) / self.sparsity_b)
        T = max(1, T) 
        
        sum_A_star_V = 0.0

        for M_a_star in list_M_a_star:
            K = self.W_k(M_a_star)
            V = self.W_v(M_a_star)

            scores = torch.bmm(Q, K.transpose(1, 2)) / (self.dim ** 0.5)
            attn = F.softmax(scores, dim=-1)

            top_values, top_indices = torch.topk(attn, T, dim=-1)
            M = torch.zeros_like(attn).scatter_(-1, top_indices, 1.0)
            
            A_star = M * attn
            A_star_V = torch.bmm(A_star, V)
            sum_A_star_V = sum_A_star_V + A_star_V

        refined_mod = self.norm(M_m_star + sum_A_star_V)
        return refined_mod