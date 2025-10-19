# 🔧 autograd_intro.py
import torch

print("=== AUTOMATIC DIFFERENTIATION (AUTOGRAD) ===")

# 1. Créer un tensor avec requires_grad=True pour tracker les opérations
x = torch.ones(2, 2, requires_grad=True)
print(f"1. Tensor x avec grad tracking: {x}")

# 2. Opérations sur le tensor
y = x + 5
print(f"\n2. y = x + 5: {y}")

# 3. Plus d'opérations
z = (3 * y**2) / x
print(f"\n3. z = (3 * y²) / x: {z}")

# 4. Calcul de la moyenne
o = z.mean()
print(f"\n4. o = mean(z): {o}")

print(f"\n=== CALCUL MANUEL DU GRADIENT ===")
# Pour comprendre ce que fait autograd, calculons à la main :
# o = mean(z) = 1/4 * sum(z)
# z = 3y²/x
# y = x + 5

# Calculons ∂o/∂x pour x = 1
# do/dz = 1/4 pour chaque élément (car mean)
# dz/dy = 6y/x = 6*(1+5)/1 = 36
# dy/dx = 1
# Donc do/dx = do/dz * dz/dy * dy/dx = 1/4 * 36 * 1 = 9

print("Calcul manuel: ∂o/∂x = 9 pour chaque élément (quand x=1)")

print(f"\n=== VÉRIFICATION AVEC AUTOGRAD ===")
# Calcul automatique du gradient
o.backward()

# Afficher le gradient calculé automatiquement
print(f"Gradient calculé par autograd: {x.grad}")