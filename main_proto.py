import os
import time
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, 
    roc_auc_score, average_precision_score, mean_absolute_error
)
from scipy.stats import pearsonr

# IMPORT PROTO-MOE
from datasets.dataloader import get_mmml_dataloaders
from models.proto_moe import ProtoMoE

# ==========================================
# Configuration & Hyperparameters
# ==========================================
DATA_PATH = "/home/syed/PhD/Conf-SMoE/datasets/CMU-MOSI/Processed/aligned_50.pkl"
RESULTS_DIR = "results/proto_moe_paper_graphs" # Separate folder for Proto-MoE results
BATCH_SIZE = 32
EPOCHS = 50
LR = 3e-4                
MISSING_RATE = 0.3 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOAD_BALANCE_COEF = 1.0  
NUM_EXPERTS = 4          

os.makedirs(RESULTS_DIR, exist_ok=True)

gate_stats = {
    'expert_load': torch.zeros(NUM_EXPERTS).to(DEVICE),
    'conf_scores': torch.zeros(NUM_EXPERTS).to(DEVICE),
    'batch_count': 0
}

def gate_hook(module, input, output):
    _, _, conf_scores, expert_mask = output
    gate_stats['expert_load'] += expert_mask.detach().sum(dim=0)
    gate_stats['conf_scores'] += conf_scores.detach().sum(dim=0)
    gate_stats['batch_count'] += conf_scores.size(0)

def reset_gate_stats():
    gate_stats['expert_load'].zero_()
    gate_stats['conf_scores'].zero_()
    gate_stats['batch_count'] = 0

# ==========================================
# Training & Evaluation Loops
# ==========================================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    
    for batch in loader:
        text, audio, vision = batch['text'].to(DEVICE), batch['audio'].to(DEVICE), batch['vision'].to(DEVICE)
        flags, label = batch['flags'].to(DEVICE), batch['label'].to(DEVICE)
        
        optimizer.zero_grad()
        # CRITICAL DIFFERENCE: Pass labels to update prototypes during training
        out, aux_loss = model(text, audio, vision, flags, labels=label)
        loss = criterion(out, label) + LOAD_BALANCE_COEF * aux_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / len(loader)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            text, audio, vision = batch['text'].to(DEVICE), batch['audio'].to(DEVICE), batch['vision'].to(DEVICE)
            flags, label = batch['flags'].to(DEVICE), batch['label'].to(DEVICE)
            
            # CRITICAL DIFFERENCE: Pass labels=None during inference to force KNN prototype matching
            out, aux_loss = model(text, audio, vision, flags, labels=None)
            loss = criterion(out, label) + LOAD_BALANCE_COEF * aux_loss
            total_loss += loss.item()
            
            probs = torch.softmax(out, dim=1)[:, 1] 
            preds = torch.argmax(out, dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            
    avg_loss = total_loss / len(loader)
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    mae = mean_absolute_error(all_labels, all_preds)
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
        pr_auc = average_precision_score(all_labels, all_probs)
        corr, _ = pearsonr(all_labels, all_preds)
        if np.isnan(corr): corr = 0.0
    except Exception:
        auc, pr_auc, corr = 0.0, 0.0, 0.0
    
    return avg_loss, acc, f1, auc, pr_auc, mae, corr, all_labels, all_preds

def evaluate_robustness_radar(model, test_loader):
    print("\n--- Running Target Modality Ablation for Radar Chart ---")
    model.eval()
    scenarios = {
        'Complete': {'drop_t': False, 'drop_a': False, 'drop_v': False},
        'w/o Text': {'drop_t': True, 'drop_a': False, 'drop_v': False},
        'w/o Audio': {'drop_t': False, 'drop_a': True, 'drop_v': False},
        'w/o Vision': {'drop_t': False, 'drop_a': False, 'drop_v': True}
    }
    accuracies = []
    labels_chart = list(scenarios.keys())
    
    for name, conditions in scenarios.items():
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                text, audio, vision = batch['text'].to(DEVICE), batch['audio'].to(DEVICE), batch['vision'].to(DEVICE)
                flags, label = batch['flags'].to(DEVICE), batch['label'].to(DEVICE)
                
                if conditions['drop_t']:
                    text = torch.zeros_like(text)
                    flags[:, 0] = False
                if conditions['drop_a']:
                    audio = torch.zeros_like(audio)
                    flags[:, 1] = False
                if conditions['drop_v']:
                    vision = torch.zeros_like(vision)
                    flags[:, 2] = False
                
                out, _ = model(text, audio, vision, flags, labels=None) # labels=None for pure inference
                preds = torch.argmax(out, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(label.cpu().numpy())
                
        acc = accuracy_score(all_labels, all_preds)
        accuracies.append(acc)
        print(f"Scenario: {name:<12} | Accuracy: {acc:.4f}")

    angles = np.linspace(0, 2 * np.pi, len(labels_chart), endpoint=False).tolist()
    accuracies += accuracies[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, accuracies, color='green', alpha=0.25)
    ax.plot(angles, accuracies, color='green', linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_chart)
    ax.set_ylim(0, 1.0)
    plt.title('Proto-MoE: Robustness on Missing Modality (Phase 2)')
    plt.savefig(os.path.join(RESULTS_DIR, 'radar_chart_robustness.png'), dpi=300)
    plt.close()

def generate_paper_graphs(history, test_labels, test_preds, model):
    print(f"\n--- Generating Proto-MoE Graphs ---")
    sns.set_theme(style="whitegrid")
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['val_acc'], label='Accuracy')
    plt.plot(epochs, history['val_f1'], label='F1 Score')
    plt.plot(epochs, history['val_auc'], label='AUC-ROC')
    plt.legend()
    plt.title("Convergence Metrics Over Epochs")
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_curve.png'))
    plt.close()

    plt.figure(figsize=(8, 5))
    loads = gate_stats['expert_load'].detach().cpu().numpy()
    labels_loads = [f"E{i}" for i in range(len(loads))]
    sns.barplot(x=labels_loads, y=loads, hue=labels_loads, palette="viridis", legend=False)
    plt.title("Expert Load Distribution (Test Set)")
    plt.ylabel("Number of Routed Samples")
    plt.savefig(os.path.join(RESULTS_DIR, 'expert_load_distribution.png'))
    plt.close()

    plt.figure(figsize=(8, 5))
    confs = (gate_stats['conf_scores'] / max(1, gate_stats['batch_count'])).detach().cpu().numpy()
    labels_confs = [f"E{i}" for i in range(len(confs))]
    sns.barplot(x=labels_confs, y=confs, hue=labels_confs, palette="magma", legend=False)
    plt.title("Average Confidence Score per Expert")
    plt.ylabel("Confidence (0-1)")
    plt.savefig(os.path.join(RESULTS_DIR, 'expert_confidence_scores.png'))
    plt.close()
    
    print(f"All graphs successfully saved to: {RESULTS_DIR}")

# ==========================================
# Main Execution
# ==========================================
def main():
    print("="*65)
    print(f"PROTO-MOE (Phase 2 SOTA) | Missing Rate: {MISSING_RATE*100}%")
    print("="*65)
    
    try:
        train_loader, valid_loader, test_loader = get_mmml_dataloaders(
            data_path=DATA_PATH, batch_size=BATCH_SIZE, missing_rate=MISSING_RATE
        )
    except KeyError as e:
        print(f"\n[ERROR] Dataset error: {e}")
        return

    sample_batch = next(iter(train_loader))
    text_dim = sample_batch['text'].shape[-1]
    audio_dim = sample_batch['audio'].shape[-1]
    vision_dim = sample_batch['vision'].shape[-1]
    
    model = ProtoMoE(
        text_dim=text_dim, audio_dim=audio_dim, vision_dim=vision_dim,
        hidden_dim=128, num_experts=NUM_EXPERTS, top_k=2, num_classes=2, dropout=0.1 
    ).to(DEVICE)
    
    model.gate.register_forward_hook(gate_hook)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    best_valid_f1 = 0.0
    best_model_state = None
    
    print(f"{'Ep':<4} | {'TrLoss':<7} | {'ValAcc':<7} | {'ValF1':<7} | {'AUC':<7} | {'MAE':<7}")
    print("-" * 65)
    
    for epoch in range(EPOCHS):
        reset_gate_stats()
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        _, val_acc, val_f1, val_auc, _, val_mae, val_corr, _, _ = evaluate(model, valid_loader, criterion)
        
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        
        marker = ""
        if val_f1 > best_valid_f1:
            best_valid_f1 = val_f1
            best_model_state = copy.deepcopy(model.state_dict())
            marker = "*"
            
        print(f"{epoch+1:<4} | {train_loss:<7.4f} | {val_acc:<7.4f} | {val_f1:<7.4f} | {val_auc:<7.4f} | {val_mae:<7.4f} {marker}")
        
    print("\n" + "="*65)
    print("PROTO-MOE FINAL TEST EVALUATION")
    print("="*65)
    
    model.load_state_dict(best_model_state)
    reset_gate_stats()
    _, test_acc, test_f1, test_auc, test_prauc, test_mae, test_corr, final_lbls, final_preds = evaluate(model, test_loader, criterion)
    
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"AUC-ROC:   {test_auc:.4f}")
    
    evaluate_robustness_radar(model, test_loader)
    generate_paper_graphs(history, final_lbls, final_preds, model)

if __name__ == '__main__':
    main()