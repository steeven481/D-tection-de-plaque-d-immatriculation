import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import time


def explore_dataset_with_timer(base_path, display_time=1.0, max_images_per_folder=3):
    """
    Explore et affiche les images avec un timer pour chaque affichage

    Args:
        base_path (str): Chemin vers le dossier racine du dataset
        display_time (float): Temps d'affichage de chaque image en secondes
        max_images_per_folder (int): Nombre max d'images à afficher par dossier
    """

    # Convertir en Path object pour une meilleure gestion des chemins
    base_dir = Path(base_path)

    # Vérifier si le dossier existe
    if not base_dir.exists():
        print(f"❌ Erreur: Le dossier {base_path} n'existe pas!")
        return

    print(f"🔍 Exploration du dataset: {base_path}")
    print(f"⏱️  Temps d'affichage: {display_time} seconde(s) par image")
    print("=" * 50)

    # Activer le mode interactif pour matplotlib
    plt.ion()

    # Liste des dossiers de caractères (trie naturelle: 0-9 puis A-Z)
    character_folders = sorted([f for f in base_dir.iterdir() if f.is_dir()])

    total_images = 0
    folder_stats = []

    # Parcourir chaque dossier de caractère
    for char_folder in character_folders:
        print(f"\n📁 Dossier: {char_folder.name}")
        print("-" * 30)

        # Lister toutes les images du dossier
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']:
            image_files.extend(char_folder.glob(ext))
            image_files.extend(char_folder.glob(ext.upper()))

        # Trier les images par nom
        image_files.sort()

        folder_stats.append((char_folder.name, len(image_files)))
        total_images += len(image_files)

        if not image_files:
            print("   Aucune image trouvée")
            continue

        print(f"   📊 {len(image_files)} images trouvées")

        # Afficher un échantillon d'images
        display_count = min(max_images_per_folder, len(image_files))

        for i, img_path in enumerate(image_files[:display_count]):
            try:
                # Charger l'image
                image = cv2.imread(str(img_path))

                if image is None:
                    print(f"   ❌ Impossible de charger: {img_path.name}")
                    continue

                # Convertir BGR (OpenCV) en RGB (Matplotlib)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Obtenir les informations de l'image
                height, width, channels = image.shape
                file_size = os.path.getsize(img_path) / 1024  # Taille en KB

                print(f"   🖼️  Image {i + 1}: {img_path.name}")
                print(f"      📐 Dimensions: {width}x{height} pixels")
                print(f"      🎨 Canaux: {channels}")
                print(f"      📦 Taille fichier: {file_size:.1f} KB")
                print(f"      ⏱️  Affichage: {display_time} seconde(s)")

                # Créer une nouvelle figure pour chaque image
                plt.figure(figsize=(8, 6))
                plt.imshow(image)
                plt.title(f"Caractère: '{char_folder.name}'\nFichier: {img_path.name}\n{width}x{height} pixels")
                plt.axis('off')
                plt.tight_layout()

                # Afficher la figure
                plt.draw()
                plt.pause(display_time)  # Affiche pendant X secondes

                # Fermer la figure après le temps imparti
                plt.close()

                # Petit délai entre les images (optionnel)
                time.sleep(0.1)

            except Exception as e:
                print(f"   💥 Erreur avec {img_path.name}: {e}")
                # Fermer toute figure ouverte en cas d'erreur
                plt.close('all')

        # Afficher un résumé si plus d'images que le maximum affiché
        if len(image_files) > display_count:
            remaining = len(image_files) - display_count
            print(f"   ... et {remaining} autres images non affichées")

    # Désactiver le mode interactif
    plt.ioff()

    # Afficher les statistiques finales
    print("\n" + "=" * 50)
    print("📊 STATISTIQUES FINALES")
    print("=" * 50)
    print(f"📁 Dossiers de caractères: {len(folder_stats)}")
    print(f"🖼️  Images totales: {total_images}")

    # Afficher le nombre d'images par caractère
    print("\n📈 Répartition par caractère:")
    for char, count in sorted(folder_stats, key=lambda x: x[1], reverse=True):
        print(f"   '{char}': {count} images")


def explorer_rapide(base_path, display_time=1.0, images_par_caractere=2):
    """
    Version ultra-rapide pour un aperçu rapide du dataset
    """
    base_dir = Path(base_path)

    if not base_dir.exists():
        print(f"❌ Dossier non trouvé: {base_path}")
        return

    print(f"🚀 APERÇU RAPIDE - {display_time}s par image")
    print("=" * 40)

    plt.ion()  # Mode interactif

    for char_folder in sorted([f for f in base_dir.iterdir() if f.is_dir()]):
        images = list(char_folder.glob("*.png")) + list(char_folder.glob("*.jpg"))

        if images:
            print(f"\n📁 {char_folder.name} ({len(images)} images):")

            for i, img_path in enumerate(images[:images_par_caractere]):
                try:
                    image = cv2.imread(str(img_path))
                    if image is not None:
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        h, w, _ = image.shape

                        plt.figure(figsize=(6, 4))
                        plt.imshow(image_rgb)
                        plt.title(f"'{char_folder.name}' - {img_path.name}")
                        plt.axis('off')
                        plt.tight_layout()

                        plt.draw()
                        plt.pause(display_time)
                        plt.close()

                        print(f"   ✅ {img_path.name} ({w}x{h})")

                except Exception as e:
                    print(f"   ❌ Erreur: {e}")
                    plt.close('all')

    plt.ioff()
    print("\n🎯 Aperçu terminé!")


def main():
    """
    Fonction principale avec menu de choix
    """
    print("🎬 EXPLORATEUR DE DATASET AVEC TIMER")
    print("=" * 40)

    # Chemins vers tes datasets
    datasets = {
        "1": ("Dataset Pré-traité (caractères)", "CCPD_Dataset_preproc/train"),
        "2": ("Dataset Original (plaques)", "CCPD_SubDataset/train")
    }

    print("Choisis le dataset à explorer:")
    for key, (name, path) in datasets.items():
        print(f"   {key}. {name}")

    choix = input("\nTon choix (1 ou 2): ").strip()

    if choix in datasets:
        nom_dataset, chemin_dataset = datasets[choix]

        print("\nChoisis le mode d'exploration:")
        print("   1. 🔍 Mode Complet (3 images/caractère)")
        print("   2. 🚀 Mode Rapide (2 images/caractère)")

        mode = input("Ton choix (1 ou 2): ").strip()

        # Demander le temps d'affichage
        try:
            temps = float(input("Temps d'affichage par image (en secondes) [1.0]: ") or "1.0")
        except:
            temps = 1.0

        if mode == "1":
            explore_dataset_with_timer(chemin_dataset, display_time=temps, max_images_per_folder=3)
        else:
            explorer_rapide(chemin_dataset, display_time=temps, images_par_caractere=2)
    else:
        print("❌ Choix invalide!")


if __name__ == "__main__":
    main()