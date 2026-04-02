import os
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import numpy as np
import random

class MMMLDataset(Dataset):
    """
    Official Multimodal Dataset Loader for the CMU-MOSI 'aligned_50.pkl' format.
    Data shape expected: (Num_Samples, Sequence_Length (50), Feature_Dim)
    Matches the exact masking formulation from the Conf-SMoE paper.
    """
    def __init__(self, data_dict, missing_rate=0.0):
        super(MMMLDataset, self).__init__()
        
        # 1. Load the real pre-extracted sequence features
        # Shapes are usually: Text (N, 50, 768), Audio (N, 50, 74), Vision (N, 50, 47)
        self.text = data_dict['text']
        self.audio = data_dict['audio']
        self.vision = data_dict['vision']
        
        # 2. Load and format labels (Handling MMML official naming conventions)
        if 'regression_labels' in data_dict:
            raw_labels = np.array(data_dict['regression_labels'])
        elif 'classification_labels' in data_dict:
            raw_labels = np.array(data_dict['classification_labels'])
        else:
            raw_labels = np.array(data_dict['labels'])
            
        if raw_labels.ndim > 1:
            raw_labels = raw_labels.squeeze()
            
        # Binary Classification: > 0 is Positive (Class 1), <= 0 is Negative (Class 0)
        # In Conf-SMoE, sentiment analysis is often treated as binary or 7-class. 
        # We stick to binary here to align with the proposed fall detection pipeline.
        self.labels = (raw_labels > 0).astype(np.int64)
        
        self.missing_rate = missing_rate
        self.num_samples = len(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 3. Fetch the raw sequences for this specific index
        t_feat = torch.tensor(self.text[idx], dtype=torch.float32)
        a_feat = torch.tensor(self.audio[idx], dtype=torch.float32)
        v_feat = torch.tensor(self.vision[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # 4. INDUCE MISSING MODALITIES (Conf-SMoE paper Section 4.1 formulation)
        # In Conf-SMoE, they generate a masking matrix M \in {0,1}^3 where 0 indicates a missing modality.
        flags = {'text': True, 'audio': True, 'vision': True}
        
        if self.missing_rate > 0:
            available_mods = ['text', 'audio', 'vision']
            
            for mod in available_mods:
                # Randomly roll to see if this sensor "fails" based on missing rate \eta
                if random.random() < self.missing_rate:
                    # Conf-SMoE constraint: Ensure at least ONE modality survives
                    if sum(flags.values()) > 1:
                        flags[mod] = False
                        
            # Zero out the entire sequence of the dropped modalities (Setting to 0 vector as per paper)
            if not flags['text']:
                t_feat = torch.zeros_like(t_feat)
            if not flags['audio']:
                a_feat = torch.zeros_like(a_feat)
            if not flags['vision']:
                v_feat = torch.zeros_like(v_feat)
                
        return {
            'text': t_feat,
            'audio': a_feat,
            'vision': v_feat,
            'flags': torch.tensor([flags['text'], flags['audio'], flags['vision']], dtype=torch.bool),
            'label': label
        }

def get_mmml_dataloaders(
    data_path="/home/syed/PhD/Conf-SMoE/datasets/CMU-MOSI/Processed/aligned_50.pkl", 
    batch_size=32, 
    missing_rate=0.3
):
    """
    Loads the real CMU-MOSI .pkl file directly from your WSL path.
    Uses encoding='latin1' which is mandatory for official MMML repository pickles.
    """
    print(f"--- Loading Real Dataset from: {data_path} (Missing Rate: {missing_rate}) ---")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found at {data_path}. Ensure your WSL path is correct.")

    # Load the pickle file (rb = read binary). 
    # encoding='latin1' is strictly required for official CMU-MOSI datasets generated in Python 2.
    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
        
    # The MMML pickle files contain 'train', 'valid', and 'test' keys
    train_data = data['train']
    valid_data = data['valid']
    test_data = data['test']
    
    # Instantiate the Datasets (Missing rate applied as per the Conf-SMoE paper)
    train_dataset = MMMLDataset(train_data, missing_rate=missing_rate)
    valid_dataset = MMMLDataset(valid_data, missing_rate=missing_rate)
    test_dataset = MMMLDataset(test_data, missing_rate=missing_rate) 
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Train samples: {len(train_dataset)} | Valid samples: {len(valid_dataset)} | Test samples: {len(test_dataset)}\n")
    
    return train_loader, valid_loader, test_loader