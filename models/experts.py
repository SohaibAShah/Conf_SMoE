import torch
import torch.nn as nn

class LSTMEncoder(nn.Module):
    """
    Processes the 50-timestep sequences from CMU-MOSI.
    Used to encode Text, Audio, and Vision into a fixed-size dense vector.
    """
    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super(LSTMEncoder, self).__init__()
        # Conf-SMOE and MMML both use a single-layer LSTM for MOSI sequential data
        self.lstm = nn.LSTM(
            input_size = input_dim,
            hidden_size = hidden_dim,
            num_layers = 1,
            batch_first = True,
            bidirectional = False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len=50, feature_dim)

        # If the input was zeroed out by our Modality Dropout in the DataLoader, 
        # the LSTM will naturally output near-zeros. The Confidence Gate will detect this!
        # This is a key part of the Conf-SMoE design: The LSTM serves as both an encoder and an implicit "expert" that can signal when its modality is missing.
        self.lstm.flatten_parameters()  # Optimize for GPU if available
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers * num_directions, batch_size, hidden_dim)

        # h_n contains the final hidden state of the sequence
        # Shape: (1, Batch, Hidden_Dim) -> squeeze to (Batch, Hidden_Dim)
        out = h_n.squeeze(0)  # (batch_size, hidden_dim)
        out = self.dropout(out)  # Apply dropout to the encoded representation
        return out  # (batch_size, hidden_dim)
    
class Expert(nn.Module):
    """
    A single Expert network in the Conf-SMoE architecture.
    Standard MoE literature (including Conf-SMoE) uses Feed-Forward Networks (FFNs) for experts.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.2):
        super(Expert, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        # x is the fused representation of the available modalities
        return self.net(x)  # (batch_size, output_dim)