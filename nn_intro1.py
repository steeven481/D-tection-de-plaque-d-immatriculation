# 🔧 nn_intro1.py
import torch
import torch.nn as nn

print("=== INTRODUCTION AUX RÉSEAUX DE NEURONES ===")

# 1. Créer une couche de convolution 1D
conv1d = nn.Conv1d(in_channels=1, out_channels=2, kernel_size=3)
print("1. Couche Conv1D créée:")
print(f"   Poids: {conv1d.weight.shape}")  # (2, 1, 3)
print(f"   Biais: {conv1d.bias.shape}")    # (2,)

# 2. Créer un tensor d'entrée
x = torch.randn(1, 1, 5)  # (batch_size, channels, length)
print(f"\n2. Tensor d'entrée x: {x.shape}")

# 3. Appliquer la convolution
y = conv1d(x)
print(f"\n3. Après convolution: {y.shape}")

# 4. Calcul manuel pour vérifier
print(f"\n4. Vérification manuelle:")
print(f"   Poids: {conv1d.weight.data}")
print(f"   Biais: {conv1d.bias.data}")
print(f"   Entrée: {x}")

# 5. Calcul de la sortie pour vérification
o = y.sum()  # Scalaire pour la dérivation
print(f"\n5. Somme des éléments de y: {o}")

# 6. Calcul du gradient avec autograd
o.backward()
print(f"\n6. Gradient ∂o/∂x calculé: {x.grad}")