# 🔧 nn_intro2.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Réseau neuronal convolutif simple pour la reconnaissance de caractères"""

    def __init__(self, num_classes=34):
        super(SimpleCNN, self).__init__()

        # Première couche convolutive
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 1 canal d'entrée (niveaux de gris), 32 canaux de sortie

        # Deuxième couche convolutive
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # Couche de pooling
        self.pool = nn.MaxPool2d(2, 2)

        # Couches fully connected
        # Après deux pools, l'image est divisée par 4 en hauteur et largeur
        # Si l'image d'entrée fait 64x64 → après pool: 16x16
        self.fc1 = nn.Linear(64 * 16 * 16, 128)  # À ajuster selon la taille d'entrée
        self.fc2 = nn.Linear(128, num_classes)

        # Dropout pour régularisation
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Propagation avant
        x = self.pool(F.relu(self.conv1(x)))  # Conv → ReLU → Pool
        x = self.pool(F.relu(self.conv2(x)))  # Conv → ReLU → Pool

        # Aplatir pour les couches fully connected
        x = x.view(x.size(0), -1)

        # Couches fully connected
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


print("=== RÉSEAU DE NEURONES COMPLET ===")

# Créer une instance du réseau
model = SimpleCNN(num_classes=34)
print("Architecture du réseau:")
print(model)

# Afficher le nombre de paramètres
total_params = sum(p.numel() for p in model.parameters())
print(f"\nNombre total de paramètres: {total_params:,}")

# Tester avec une image d'exemple
batch_size = 4
example_input = torch.randn(batch_size, 1, 64, 64)  # Batch de 4 images 64x64
output = model(example_input)
print(f"\nSortie pour un batch de {batch_size} images: {output.shape}")
print(f"Probabilités par classe: {torch.softmax(output, dim=1)}")