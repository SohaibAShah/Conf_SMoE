import torch
import torch.nn as nn

class ConfidenceGate(nn.Module):
    def __init__(self, input_dim, num_experts, top_k):
        super(ConfidenceGate, self).__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.top_k = top_k

        # Linear layer that maps the input features to  a logit for each expert
        self.w_gate = nn.Linear(input_dim, num_experts)


    def forward(self, x):
        # 1. Calculate raw gate values (logits) for each expert
        logits = self.w_gate(x) 

        # 2. INDEPENFENT CONFIDENCE SCORES #(The core novelty of Conf-SMoE)
        # Instead of F.softmax(logits, dim=1), we use sigmoid.
        # This evaluates if an input is "confident" enough for each expert independently.
        conf_scores = torch.sigmoid(logits)  # Shape: [batch_size, num_experts]

        # 3. Top-K Selection
        # We pick the top 'k' experts with the highest confidence scores
        topk_conf, topk_indices = torch.topk(conf_scores, k=self.top_k, dim=1)

        # 4. Normalization
        # We normalize the selected confidence scores to sum to 1 for the chosen experts
        # Adding 1e-9 prevents division by zero if all confidences are absolutely 0.
        topk_weights = topk_conf / (topk_conf.sum(dim=1, keepdim=True) + 1e-9)

        # 5. Create a boolean mask for the selected experts (used later for the loss)
        expert_mask = torch.zeros_like(conf_scores).scatter_(1, topk_indices, 1.0)  # Shape: [batch_size, num_experts]

        return topk_weights, topk_indices, conf_scores, expert_mask