# 📁 install_dependencies.py
import subprocess
import sys
import os



def run_command(command):
    """Exécute une commande et affiche le résultat"""
    print(f"🔧 Exécution: {command}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ Succès: {command}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Erreur avec {command}: {e}")
        print(f"Message d'erreur: {e.stderr}")
        return False


def main():
    print("🎯 INSTALLATION DES DÉPENDANCES POUR TP3")
    print("=" * 50)

    # Liste des commandes d'installation
    commands = [
        "python -m pip install --upgrade pip",
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu",
        "pip install opencv-python numpy pandas scikit-learn matplotlib seaborn",
        "pip install pathlib2 Pillow tqdm"
    ]

    # Exécuter chaque commande
    success_count = 0
    for cmd in commands:
        if run_command(cmd):
            success_count += 1

    # Vérification finale
    print(f"\n📊 RÉSULTAT DE L'INSTALLATION:")
    print(f"   ✅ Commandes réussies: {success_count}/{len(commands)}")

    if success_count == len(commands):
        print("🎉 TOUTES LES DÉPENDANCES SONT INSTALLÉES!")

        # Test d'import
        print("\n🧪 TEST DES IMPORTS...")
        try:
            import torch
            import cv2
            import numpy as np
            import matplotlib.pyplot as plt
            print("✅ Tous les imports fonctionnent!")
            print(f"   - PyTorch version: {torch.__version__}")
            print(f"   - OpenCV version: {cv2.__version__}")
            print(f"   - NumPy version: {np.__version__}")
        except ImportError as e:
            print(f"❌ Erreur d'import: {e}")
    else:
        print("❌ Certaines installations ont échoué. Réessayez.")


if __name__ == "__main__":
    main()