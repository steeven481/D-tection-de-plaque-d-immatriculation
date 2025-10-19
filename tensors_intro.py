# 🔧 tensors_intro.py - CODE COMPLÉTÉ
from __future__ import print_function
import torch
import numpy as np

print("=== DÉCLARATIONS DE TENSORS ===")

# 1. Déclarer (sans initialiser) un Tensor pyTorch (3x2)
x = torch.empty(3, 2)
print("1. Tensor non initialisé (3x2):")
print(x)

# 2. Déclarer et initialiser un Tensor pyTorch (3x2) avec des zéros
x = torch.zeros(3, 2, dtype=torch.long)
print("\n2. Tensor initialisé à zéro (3x2):")
print(x)

# 3. Déclarer un Tensor (4,2) dont tous les éléments sont initialisés à zéro
x = torch.zeros(4, 2)
print("\n3. Tensor (4x2) initialisé à zéro:")
print(x)

# 4. Déclarer un Tensor (5x3) aléatoirement initialisé
x = torch.randn(5, 3)
print("\n4. Tensor (5x3) aléatoire:")
print(x)

# 5. Déclarer un Tensor (3x3) avec des valeurs suivant une loi normale
x = torch.randn(3, 3)
print("\n5. Tensor (3x3) loi normale:")
print(x)

# 6. Déclarer un batch de 10 Tensor (3x3) initialisé aléatoirement
batch = torch.randn(10, 3, 3)
print("\n6. Batch de 10 Tensor (3x3):")
print(batch.shape)  # Affiche la forme: (10, 3, 3)

print("\n=== OPÉRATIONS SUR LES TENSORS ===")

# 7. Additionner un Tensor (2x2) avec un scalaire
x = torch.ones(2, 2)
z = x + 5
print("7. Addition avec scalaire:")
print(f"x = {x}")
print(f"x + 5 = {z}")

# 8. Additionner deux Tensors (2x2)
x = torch.tensor([[1, 2], [3, 4]])
y = torch.tensor([[5, 6], [7, 8]])
z = x + y
print("\n8. Addition de deux tensors:")
print(f"x = {x}")
print(f"y = {y}")
print(f"x + y = {z}")

# 9. Multiplier un Tensor (5x2) par un Tensor (2x3) - produit matriciel
a = torch.randn(5, 2)
b = torch.randn(2, 3)
c = torch.mm(a, b)  # Matrix multiplication
print("\n9. Produit matriciel (5x2) x (2x3):")
print(f"a shape: {a.shape}")
print(f"b shape: {b.shape}")
print(f"résultat shape: {c.shape}")

# 10. Multiplier 2 batch de 3 Tensor (2x2)
batch1 = torch.randn(3, 2, 2)
batch2 = torch.randn(3, 2, 2)
r = batch1 * batch2  # Multiplication élément par élément
print("\n10. Multiplication de batch:")
print(f"batch1 shape: {batch1.shape}")
print(f"batch2 shape: {batch2.shape}")
print(f"r shape: {r.shape}")

print("\n=== INDEXATION ET MANIPULATION ===")

# 11. Déclarer un Tensor de 9 éléments puis le formater en (3x3)
v = torch.arange(9)  # [0, 1, 2, ..., 8]
v = v.view(3, 3)     # Redimensionne en (3x3)
print("11. Redimensionnement:")
print(f"Tensor original: {torch.arange(9)}")
print(f"Après view(3,3): {v}")

# 12. Concaténer deux Tensor (2x2)
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
c = torch.cat([a, b], dim=0)  # Concaténation verticale
print("\n12. Concaténation verticale:")
print(f"a = {a}")
print(f"b = {b}")
print(f"concat verticale = {c}")

# 13. Déclarer un Tensor (10,5) et afficher sa première colonne
a = torch.randn(10, 5)
print("\n13. Indexation:")
print(f"Tensor (10,5): {a.shape}")
print(f"Première colonne: {a[:, 0]}")  # Toutes les lignes, colonne 0