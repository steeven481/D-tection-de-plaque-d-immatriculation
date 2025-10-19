# 📁 install_pytorch_alternative.py
import subprocess
import sys


def install_pytorch_alternative():
    print("🔄 ESSAI D'INSTALLATION ALTERNATIVE POUR PyTorch")
    print("=" * 50)

    # Essayer différentes méthodes d'installation
    methods = [
        # Méthode 1: Version CPU seulement
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --user",

        # Méthode 2: Sans dépendances (puis les installer séparément)
        "pip install torch --index-url https://download.pytorch.org/whl/cpu --no-deps --user",

        # Méthode 3: Version plus ancienne mais stable
        "pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cpu --user",

        # Méthode 4: Avec conda si disponible
        "conda install pytorch torchvision torchaudio cpuonly -c pytorch"
    ]

    for i, method in enumerate(methods, 1):
        print(f"\n🔧 Essai méthode {i}: {method}")
        try:
            result = subprocess.run(method, shell=True, check=True, capture_output=True, text=True)
            print(f"✅ SUCCÈS avec méthode {i}")

            # Si méthode 2 réussit, installer les dépendances manquantes
            if i == 2:
                print("📦 Installation des dépendances manquantes...")
                subprocess.run("pip install typing-extensions future --user", shell=True)

            break
        except subprocess.CalledProcessError as e:
            print(f"❌ Échec méthode {i}: {e.stderr}")
            continue
    else:
        print("\n💡 SOLUTION MANUELLE REQUISE:")
        print("1. Téléchargez Python 3.11 depuis python.org")
        print("2. Utilisez cet environnement virtuel:")
        print("   python -m venv tp3_env")
        print("   tp3_env\\Scripts\\activate")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")


if __name__ == "__main__":
    install_pytorch_alternative()