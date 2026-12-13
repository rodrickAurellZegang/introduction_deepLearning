from train_optim import train_model, val_loader, test_loader, device
from evaluate import evaluate_model

# 1. Entraîner les deux meilleurs candidats de la partie 3
candidates = {}
for opt in ["RMSprop", "Adam"]:
    print(f"\n=== Entraînement {opt} ===")
    candidates[opt] = train_model(opt, learning_rate=0.001)

# 2. Sélection du meilleur modèle sur la VALIDATION (critère : AUC)
val_scores = {}
for opt, model in candidates.items():
    print(f"\n[Validation] {opt}")
    val_scores[opt] = evaluate_model(model, val_loader, device)

best_opt = max(val_scores, key=lambda o: val_scores[o]["auc"])
print(f"\nMeilleur modèle sur la validation : {best_opt}")

# 3. Évaluation finale sur le TEST (une seule fois)
print(f"\n[Test] {best_opt}")
evaluate_model(candidates[best_opt], test_loader, device)
