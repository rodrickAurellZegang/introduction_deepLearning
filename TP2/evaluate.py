import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

def evaluate_model(model, test_loader, device):
    model.eval()
    all_targets = []
    all_preds_probs = []

    with torch.no_grad():  # Désactiver le calcul des gradients
        for batch in test_loader:
            inputs, targets = batch["features"].to(device), batch["labels"].to(device)
            outputs = model(inputs)

            # Stocker les probabilités et les cibles pour sklearn
            all_targets.extend(targets.cpu().numpy())
            all_preds_probs.extend(outputs.cpu().numpy())

    # Conversion en numpy array (aplati en vecteur 1D pour sklearn)
    all_targets = np.array(all_targets).ravel()
    all_preds_probs = np.array(all_preds_probs).ravel()

    # Prédictions binaires (seuil à 0.5)
    all_preds_classes = (all_preds_probs > 0.5).astype(int)

    # Calcul des métriques
    precision = precision_score(all_targets, all_preds_classes)
    recall = recall_score(all_targets, all_preds_classes)
    f1 = f1_score(all_targets, all_preds_classes)
    auc = roc_auc_score(all_targets, all_preds_probs)

    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    return {"precision": precision, "recall": recall, "f1": f1, "auc": auc}
