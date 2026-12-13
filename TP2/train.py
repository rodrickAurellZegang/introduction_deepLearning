import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import CardioDataset

# ===== Données (même split que dans dataset.py) =====
dataset = CardioDataset("data/cardio_train.csv")
generator = torch.Generator().manual_seed(42)
train_set, val_set, test_set = random_split(dataset, [0.8, 0.1, 0.1], generator=generator)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

batch = next(iter(train_loader))

# ===== Modèle =====
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()  # Sortie binaire [0, 1]
        )

    def forward(self, x):
        return self.net(x)

# ===== Partie 2 — Entraînement avec régularisation L1 / L2 manuelle =====
import sys

# Lambdas passés en argument : python train.py <l1_lambda> <l2_lambda>
l1_lambda = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
l2_lambda = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3

torch.manual_seed(0)

# Initialisation
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device} | l1_lambda={l1_lambda} | l2_lambda={l2_lambda}")

model = MLP(input_size=batch['features'].shape[1], hidden_size=128).to(device)
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

@torch.no_grad()
def val_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    for b in loader:
        x, y = b["features"].to(device), b["labels"].to(device)
        preds = (model(x) > 0.5).float()
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / total

for epoch in range(10):
    model.train()
    base_sum, pen_sum, n = 0.0, 0.0, 0
    for batch in train_loader:
        inputs, targets = batch["features"].to(device), batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        base_loss = criterion(outputs, targets)

        # Calcul de la pénalité L1 (somme des valeurs absolues des poids)
        l1_penalty = sum(p.abs().sum() for p in model.parameters())

        # Calcul de la pénalité L2 (somme des carrés des poids)
        l2_penalty = sum(p.pow(2).sum() for p in model.parameters())

        # Loss totale
        loss = base_loss + l1_lambda * l1_penalty + l2_lambda * l2_penalty

        loss.backward()
        optimizer.step()

        base_sum += base_loss.item()
        pen_sum += (l1_lambda * l1_penalty + l2_lambda * l2_penalty).item()
        n += 1

    print(f"Epoch {epoch+1:02d} | BCE={base_sum/n:.4f} | penalite={pen_sum/n:.4f} | val_acc={val_accuracy(model, val_loader):.4f}")
