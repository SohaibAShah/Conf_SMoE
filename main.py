import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, 
    roc_auc_score, average_precision_score, mean_absolute_error, confusion_matrix
)
from scipy.stats import pearsonr

# Import the modules we just built
from datasets.dataloader import get_mmml_dataloaders
from models.conf_smoe import ConfSMoE

# ==========================================
# Configuration & Hyperparameters
# ==========================================
DATA_PATH = "/home/syed/PhD/Conf-SMoE/datasets/CMU-MOSI/Processed/aligned_50.pkl"
RESULTS_DIR = "results/conf_smoe_paper_graphs"
BATCH_SIZE = 32
EPOCHS = 50
LR = 3e-4
MISSING_RATE = 0.3 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOAD_BALANCE_COEF = 1.0

NUM_EXPERTS = 4

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# Forward Hook for Expert Tracking (Figures 5, 8, 9, 10)
# ==========================================
# We use this to quietly capture the internal routing stats without altering the model file
gate_stats = {
    'expert_load': torch.zeros(NUM_EXPERTS).to(DEVICE),
    'conf_scores': torch.zeros(NUM_EXPERTS).to(DEVICE),
    'batch_count': 0
}

def gate_hook(module, input, output):
    """Captures the outputs of the Confidence Gate during the forward pass."""
    # output format from ConfidenceGate: (topk_weights, topk_indices, conf_scores, expert_mask)
    _, _, conf_scores, expert_mask = output
    # Ensure we detach to prevent memory leaks and allow numpy conversion later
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
        out, aux_loss = model(text, audio, vision, flags)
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
            
            out, aux_loss = model(text, audio, vision, flags)
            loss = criterion(out, label) + LOAD_BALANCE_COEF * aux_loss
            total_loss += loss.item()
            
            probs = torch.softmax(out, dim=1)[:, 1] # Probability for Class 1
            preds = torch.argmax(out, dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            
    avg_loss = total_loss / len(loader)
    
    # Official Paper Metrics (Table 1 & 2)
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

# ==========================================
# Paper-Specific Graph Generation
# ==========================================
def evaluate_robustness_radar(model, test_loader):
    """Generates the Robustness Radar Chart (Figure 4 in Conf-SMoE Paper)"""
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
                
                # Force specific dropouts for the radar test
                if conditions['drop_t']:
                    text = torch.zeros_like(text)
                    flags[:, 0] = False
                if conditions['drop_a']:
                    audio = torch.zeros_like(audio)
                    flags[:, 1] = False
                if conditions['drop_v']:
                    vision = torch.zeros_like(vision)
                    flags[:, 2] = False
                
                out, _ = model(text, audio, vision, flags)
                preds = torch.argmax(out, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(label.cpu().numpy())
                
        acc = accuracy_score(all_labels, all_preds)
        accuracies.append(acc)
        print(f"Scenario: {name:<12} | Accuracy: {acc:.4f}")

    # Plot Radar Chart
    angles = np.linspace(0, 2 * np.pi, len(labels_chart), endpoint=False).tolist()
    accuracies += accuracies[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, accuracies, color='blue', alpha=0.25)
    ax.plot(angles, accuracies, color='blue', linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_chart)
    ax.set_ylim(0, 1.0)
    plt.title('Performance Drop on Single Missing Modality (Fig. 4)')
    plt.savefig(os.path.join(RESULTS_DIR, 'radar_chart_robustness.png'), dpi=300)
    plt.close()

def generate_paper_graphs(history, test_labels, test_preds, model):
    print(f"\n--- Generating Official Conf-SMoE Paper Graphs ---")
    sns.set_theme(style="whitegrid")
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Metrics Curves
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history['val_acc'], label='Accuracy')
    plt.plot(epochs, history['val_f1'], label='F1 Score')
    plt.plot(epochs, history['val_auc'], label='AUC-ROC')
    plt.legend()
    plt.title("Convergence Metrics Over Epochs")
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_curve.png'))
    plt.close()

    # 2. Expert Load Bar Chart (Fig 5, 8, 9)
    plt.figure(figsize=(8, 5))
    # Added .detach() to prevent RuntimeError and fixed Seaborn hue deprecation warning
    loads = gate_stats['expert_load'].detach().cpu().numpy()
    labels_loads = [f"E{i}" for i in range(len(loads))]
    sns.barplot(x=labels_loads, y=loads, hue=labels_loads, palette="viridis", legend=False)
    plt.title("Expert Load Distribution (Test Set)")
    plt.ylabel("Number of Routed Samples")
    plt.savefig(os.path.join(RESULTS_DIR, 'expert_load_distribution.png'))
    plt.close()

    # 3. Confidence Scores Tracking
    plt.figure(figsize=(8, 5))
    # Added .detach() to prevent RuntimeError and fixed Seaborn hue deprecation warning
    confs = (gate_stats['conf_scores'] / max(1, gate_stats['batch_count'])).detach().cpu().numpy()
    labels_confs = [f"E{i}" for i in range(len(confs))]
    sns.barplot(x=labels_confs, y=confs, hue=labels_confs, palette="magma", legend=False)
    plt.title("Average Confidence Score per Expert")
    plt.ylabel("Confidence (0-1)")
    plt.savefig(os.path.join(RESULTS_DIR, 'expert_confidence_scores.png'))
    plt.close()

    # 4. Expert Representation Cosine Similarity (Figure 10)
    from sklearn.metrics.pairwise import cosine_similarity
    weights = []
    for i in range(len(model.experts)):
        # Extract the flattened weights of the first layer of each expert
        w = model.experts[i].net[0].weight.detach().cpu().numpy().flatten()
        weights.append(w)
    sim_matrix = cosine_similarity(np.array(weights))

    plt.figure(figsize=(8, 6))
    sns.heatmap(sim_matrix, annot=True, cmap="YlGnBu", 
                xticklabels=[f"E{i}" for i in range(len(weights))], 
                yticklabels=[f"E{i}" for i in range(len(weights))])
    plt.title("Cosine Similarity Between Experts (Fig 10)")
    plt.savefig(os.path.join(RESULTS_DIR, 'expert_similarity_heatmap.png'))
    plt.close()
    
    print(f"All graphs successfully saved to: {RESULTS_DIR}")

# ==========================================
# Main Execution
# ==========================================
def main():
    print("="*65)
    print(f"Conf-SMoE Official Metric Tracking | Missing Rate: {MISSING_RATE*100}%")
    print("="*65)
    
    try:
        train_loader, valid_loader, test_loader = get_mmml_dataloaders(
            data_path=DATA_PATH, batch_size=BATCH_SIZE, missing_rate=MISSING_RATE
        )
    except KeyError as e:
        print(f"\n[ERROR] Key missing in dataset: {e}")
        print("-> The official CMU-MOSI 'aligned_50.pkl' file names the labels array")
        print("   as 'regression_labels' or 'classification_labels' instead of 'labels'.")
        
        import pickle
        with open(DATA_PATH, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        print(f"-> Available keys in your dataset's 'train' split: {list(data['train'].keys())}\n")
        print("Please update 'datasets/dataloader.py' to handle these specific keys.")
        return
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # ---------------------------------------------------------
    # DYNAMIC DIMENSION DETECTION (Fixes the dimension mismatch)
    # ---------------------------------------------------------
    sample_batch = next(iter(train_loader))
    text_dim = sample_batch['text'].shape[-1]
    audio_dim = sample_batch['audio'].shape[-1]
    vision_dim = sample_batch['vision'].shape[-1]
    
    print(f"-> Detected Data Dimensions: Text={text_dim}, Audio={audio_dim}, Vision={vision_dim}")
    
    model = ConfSMoE(
        text_dim=text_dim, audio_dim=audio_dim, vision_dim=vision_dim,
        hidden_dim=128, num_experts=NUM_EXPERTS, top_k=2, num_classes=2, dropout=0.2
    ).to(DEVICE)
    
    # Attach Forward Hook to the Gate to track load and confidence
    model.gate.register_forward_hook(gate_hook)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    best_valid_f1 = 0.0
    best_model_state = None
    
    print(f"{'Ep':<4} | {'TrLoss':<7} | {'ValAcc':<7} | {'ValF1':<7} | {'AUC':<7} | {'MAE':<7} | {'Corr':<7}")
    print("-" * 65)
    
    for epoch in range(EPOCHS):
        reset_gate_stats() # Reset stats each epoch so they don't accumulate indefinitely
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        
        # Evaluate on validation set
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
            
        print(f"{epoch+1:<4} | {train_loss:<7.4f} | {val_acc:<7.4f} | {val_f1:<7.4f} | {val_auc:<7.4f} | {val_mae:<7.4f} | {val_corr:<7.4f} {marker}")
        
    print("\n" + "="*65)
    print("FINAL TEST EVALUATION (Using Best Validation Model)")
    print("="*65)
    
    # Load best model for final metrics
    model.load_state_dict(best_model_state)
    
    # 1. Clear the gate stats, then run the final test evaluation to get pure test-set routing stats
    reset_gate_stats()
    _, test_acc, test_f1, test_auc, test_prauc, test_mae, test_corr, final_lbls, final_preds = evaluate(model, test_loader, criterion)
    
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"AUC-ROC:   {test_auc:.4f}")
    print(f"PR-AUC:    {test_prauc:.4f}")
    print(f"MAE:       {test_mae:.4f}")
    print(f"Pearson r: {test_corr:.4f}")
    
    # 2. Run the specialized Modality Robustness Radar test
    evaluate_robustness_radar(model, test_loader)
    
    # 3. Generate the heatmaps, load bars, and metric curves
    generate_paper_graphs(history, final_lbls, final_preds, model)

if __name__ == '__main__':
    import copy # Added for deepcopying the best model state
    main()