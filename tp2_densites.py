import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import csv
import json
from datetime import datetime
from collections import Counter


class DensityClassifier:
    """
    Classifieur par densités (zoning) et K plus proches voisins
    """

    def __init__(self, n_zones=5, m_zones=5, k=5):
        """
        Args:
            n_zones (int): Nombre de zones verticales
            m_zones (int): Nombre de zones horizontales
            k (int): Nombre de voisins pour KPPV
        """
        self.n_zones = n_zones
        self.m_zones = m_zones
        self.d = n_zones * m_zones  # Dimension du vecteur
        self.k = k
        self.train_vectors = []  # Vecteurs d'apprentissage
        self.train_labels = []  # Labels d'apprentissage
        self.classes = []  # Liste des classes
        self.results_dir = None  # Dossier pour sauvegarder les résultats

    def setup_results_directory(self, base_dir="results_tp2"):
        """
        Crée le dossier de résultats avec timestamp
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = Path(f"{base_dir}_{timestamp}")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 Dossier de résultats créé: {self.results_dir}")
        return self.results_dir

    def extract_densities(self, image):
        """
        Extrait les densités de pixels par zoning

        Args:
            image: Image binarisée du caractère

        Returns:
            vector: Vecteur caractéristique de dimension n_zones * m_zones
        """
        # S'assurer que l'image est en niveaux de gris
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Binariser l'image
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

        height, width = binary.shape

        # Calculer la taille de chaque zone
        zone_height = height // self.m_zones
        zone_width = width // self.n_zones

        densities = []

        # Parcourir chaque zone
        for i in range(self.m_zones):
            for j in range(self.n_zones):
                # Définir les coordonnées de la zone
                y_start = i * zone_height
                y_end = (i + 1) * zone_height if i < self.m_zones - 1 else height
                x_start = j * zone_width
                x_end = (j + 1) * zone_width if j < self.n_zones - 1 else width

                # Extraire la zone
                zone = binary[y_start:y_end, x_start:x_end]

                # Compter les pixels du caractère (blancs)
                white_pixels = np.sum(zone > 0)

                # Surface de la zone
                zone_area = zone.shape[0] * zone.shape[1]

                # Densité normalisée
                density = white_pixels / zone_area if zone_area > 0 else 0
                densities.append(density)

        return np.array(densities)

    def train(self, train_path):
        """
        Phase d'apprentissage: stocke tous les vecteurs de caractéristiques

        Args:
            train_path: Chemin vers le dataset d'apprentissage
        """
        print("🎓 PHASE D'APPRENTISSAGE - DENSITÉS")
        print("=" * 50)

        base_dir = Path(train_path)
        self.classes = sorted([d.name for d in base_dir.iterdir() if d.is_dir()])

        self.train_vectors = []
        self.train_labels = []

        # Parcourir toutes les classes et images
        for cls in self.classes:
            print(f"📁 Traitement de la classe: {cls}")
            class_path = base_dir / cls

            image_files = []
            for ext in ['*.png', '*.jpg', '*.jpeg']:
                image_files.extend(class_path.glob(ext))
                image_files.extend(class_path.glob(ext.upper()))

            class_vectors = 0

            for img_path in image_files:
                try:
                    image = cv2.imread(str(img_path))
                    if image is not None:
                        vector = self.extract_densities(image)
                        self.train_vectors.append(vector)
                        self.train_labels.append(cls)
                        class_vectors += 1
                except Exception as e:
                    print(f"   ❌ Erreur avec {img_path.name}: {e}")

            print(f"   ✅ {class_vectors} vecteurs extraits")

        self.train_vectors = np.array(self.train_vectors)
        self.train_labels = np.array(self.train_labels)

        print(f"\n🎯 Apprentissage terminé!")
        print(f"   📊 Vecteurs stockés: {len(self.train_vectors)}")
        print(f"   📈 Dimension des vecteurs: {self.d}")
        print(f"   👥 Nombre de classes: {len(self.classes)}")
        print(f"   🔍 Paramètre K: {self.k}")

        # Sauvegarder les statistiques d'apprentissage
        self.save_training_stats()

    def save_training_stats(self):
        """
        Sauvegarde les statistiques de l'apprentissage
        """
        if not self.results_dir:
            return

        stats = {
            'date_entrainement': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'zones_verticales': self.n_zones,
            'zones_horizontales': self.m_zones,
            'dimension_vecteur': self.d,
            'parametre_k': self.k,
            'nombre_classes': len(self.classes),
            'vecteurs_par_classe': {}
        }

        for cls in self.classes:
            count = np.sum(self.train_labels == cls)
            # Conversion en type Python natif pour la sérialisation JSON
            stats['vecteurs_par_classe'][cls] = int(count)

        # Sauvegarder en JSON
        stats_path = self.results_dir / 'statistiques_apprentissage.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        print(f"📊 Statistiques d'apprentissage sauvegardées")

    def euclidean_distance(self, vec1, vec2):
        """
        Calcule la distance euclidienne entre deux vecteurs
        """
        return np.sqrt(np.sum((vec1 - vec2) ** 2))

    def find_k_nearest_neighbors(self, test_vector):
        """
        Trouve les K plus proches voisins d'un vecteur de test

        Args:
            test_vector: Vecteur à classifier

        Returns:
            list: Indices des K plus proches voisins
        """
        distances = []

        for i, train_vector in enumerate(self.train_vectors):
            dist = self.euclidean_distance(test_vector, train_vector)
            distances.append((dist, i))

        # Trier par distance et prendre les K premiers
        distances.sort(key=lambda x: x[0])
        k_nearest_indices = [idx for _, idx in distances[:self.k]]

        return k_nearest_indices

    def predict_proba(self, image):
        """
        Calcule les probabilités a posteriori pour une image avec KPPV

        Args:
            image: Image à classifier

        Returns:
            dict: Probabilités pour chaque classe
        """
        test_vector = self.extract_densities(image)
        k_nearest_indices = self.find_k_nearest_neighbors(test_vector)

        # Obtenir les labels des K plus proches voisins
        k_nearest_labels = [self.train_labels[i] for i in k_nearest_indices]

        # Compter le nombre de voisins par classe
        label_counts = Counter(k_nearest_labels)

        # Calculer les probabilités: p2(Ci) = ki / K
        probabilities = {}
        for cls in self.classes:
            ki = label_counts.get(cls, 0)
            probabilities[cls] = ki / self.k

        return probabilities

    def predict(self, image):
        """
        Prédit la classe la plus probable

        Returns:
            str: Classe prédite
        """
        probabilities = self.predict_proba(image)
        return max(probabilities.items(), key=lambda x: x[1])[0]

    def evaluate(self, test_path):
        """
        Évalue le classifieur sur la base de test

        Args:
            test_path: Chemin vers le dataset de test

        Returns:
            tuple: (accuracy, liste des probabilités)
        """
        print("\n🧪 PHASE D'ÉVALUATION - DENSITÉS")
        print("=" * 50)

        base_dir = Path(test_path)
        y_true = []
        y_pred = []
        all_probabilities = []
        detailed_results = []

        for cls in self.classes:
            class_path = base_dir / cls
            if not class_path.exists():
                continue

            image_files = []
            for ext in ['*.png', '*.jpg', '*.jpeg']:
                image_files.extend(class_path.glob(ext))
                image_files.extend(class_path.glob(ext.upper()))

            print(f"📁 Test classe {cls}: {len(image_files)} images")

            for img_path in image_files:
                try:
                    image = cv2.imread(str(img_path))
                    if image is not None:
                        # Prédiction
                        true_class = cls
                        pred_class = self.predict(image)
                        probabilities = self.predict_proba(image)

                        y_true.append(true_class)
                        y_pred.append(pred_class)

                        # Sauvegarder les résultats détaillés
                        result_detail = {
                            'image': img_path.name,
                            'true_class': true_class,
                            'predicted_class': pred_class,
                            'correct': true_class == pred_class,
                            'probabilities': probabilities
                        }
                        detailed_results.append(result_detail)

                        # Sauvegarder les probabilités pour la combinaison
                        prob_dict = {'image': img_path.name, 'true_class': true_class}
                        prob_dict.update(probabilities)
                        all_probabilities.append(prob_dict)

                except Exception as e:
                    print(f"   ❌ Erreur avec {img_path.name}: {e}")

        # Calcul des performances
        correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        total = len(y_true)
        accuracy = correct / total if total > 0 else 0

        print(f"\n📈 PERFORMANCES DU CLASSIFIEUR KPPV")
        print(f"🎯 Exactitude globale: {accuracy:.3f} ({accuracy * 100:.1f}%)")
        print(f"📊 Correct: {correct}/{total}")
        print(f"🔍 Paramètre K utilisé: {self.k}")

        # Calcul des performances par classe
        print("\n📊 PERFORMANCES PAR CLASSE:")
        class_stats = {}
        for cls in self.classes:
            class_correct = sum(1 for i in range(len(y_true))
                                if y_true[i] == cls and y_pred[i] == cls)
            class_total = sum(1 for true in y_true if true == cls)
            class_accuracy = class_correct / class_total if class_total > 0 else 0
            class_stats[cls] = (class_correct, class_total, class_accuracy)
            print(f"   {cls}: {class_correct}/{class_total} ({class_accuracy * 100:.1f}%)")

        # Sauvegarder les résultats détaillés
        self.save_detailed_results(detailed_results, class_stats, accuracy)

        # Sauvegarder les probabilités pour la combinaison
        self.save_probabilities(all_probabilities)

        return accuracy, all_probabilities, detailed_results

    def save_detailed_results(self, detailed_results, class_stats, accuracy):
        """
        Sauvegarde les résultats détaillés de l'évaluation
        """
        if not self.results_dir:
            return

        # Sauvegarder les résultats détaillés en JSON
        results_path = self.results_dir / 'resultats_detailles.json'

        results_summary = {
            'date_evaluation': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'parametres_classifieur': {
                'zones_verticales': self.n_zones,
                'zones_horizontales': self.m_zones,
                'dimension': self.d,
                'k_voisins': self.k
            },
            'performance_globale': {
                'accuracy': float(accuracy),  # Conversion en float Python
                'correct': int(sum(1 for r in detailed_results if r['correct'])),
                'total': int(len(detailed_results))
            },
            'performance_par_classe': {},
            'resultats_images': detailed_results
        }

        for cls, (correct, total, acc) in class_stats.items():
            # Conversion en types Python natifs
            results_summary['performance_par_classe'][cls] = {
                'correct': int(correct),
                'total': int(total),
                'accuracy': float(acc)
            }

        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, indent=2, ensure_ascii=False)

        # Sauvegarder un résumé en CSV
        csv_path = self.results_dir / 'resume_performances.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Classe', 'Correct', 'Total', 'Accuracy'])
            for cls, (correct, total, acc) in class_stats.items():
                writer.writerow([cls, int(correct), int(total), f"{float(acc):.3f}"])

            # Calcul des totaux globaux
            global_correct = sum(int(correct) for correct, _, _ in class_stats.values())
            global_total = sum(int(total) for _, total, _ in class_stats.values())
            writer.writerow(['GLOBAL', global_correct, global_total, f"{float(accuracy):.3f}"])

        print(f"📋 Résultats détaillés sauvegardés")

    def save_probabilities(self, probabilities):
        """
        Sauvegarde les probabilités pour la combinaison en format CSV
        """
        if not probabilities:
            print("❌ Aucune probabilité à sauvegarder")
            return

        # Les clés (colonnes) sont les clés du premier dictionnaire
        fieldnames = ['image', 'true_class'] + self.classes

        if self.results_dir:
            prob_path = self.results_dir / 'probabilites_tp2.csv'
        else:
            prob_path = 'probabilites_tp2.csv'

        with open(prob_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for prob_dict in probabilities:
                writer.writerow(prob_dict)

        print(f"💾 Probabilités sauvegardées dans '{prob_path}'")

    def save_model(self, filename='classifieur_densites.pkl'):
        """
        Sauvegarde le modèle entraîné
        """
        if self.results_dir:
            model_path = self.results_dir / filename
        else:
            model_path = Path(filename)

        model_data = {
            'train_vectors': self.train_vectors,
            'train_labels': self.train_labels,
            'classes': self.classes,
            'n_zones': self.n_zones,
            'm_zones': self.m_zones,
            'k': self.k,
            'd': self.d,
            'date_sauvegarde': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        # Sauvegarder aussi en JSON lisible
        if self.results_dir:
            json_path = self.results_dir / 'modele_info.json'
            model_info = {
                'classes': self.classes,
                'zones_verticales': self.n_zones,
                'zones_horizontales': self.m_zones,
                'dimension': self.d,
                'k_voisins': self.k,
                'nombre_vecteurs': len(self.train_vectors),
                'date_sauvegarde': model_data['date_sauvegarde']
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)

        print(f"💾 Modèle sauvegardé dans '{model_path}'")

    def load_model(self, filename='classifieur_densites.pkl'):
        """
        Charge un modèle entraîné
        """
        model_path = Path(filename)
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.train_vectors = data['train_vectors']
            self.train_labels = data['train_labels']
            self.classes = data['classes']
            self.n_zones = data['n_zones']
            self.m_zones = data['m_zones']
            self.k = data['k']
            self.d = data['d']
        print(f"📂 Modèle chargé depuis '{filename}'")


def visualiser_zoning(classifier, results_dir):
    """
    Fonction pour visualiser le zoning sur des exemples
    """
    print("\n👁️ VISUALISATION DU ZONING")
    print("=" * 40)

    # Prendre un exemple de chaque type de caractère
    base_path = "CCPD_Dataset_preproc/train"
    base_dir = Path(base_path)

    classes = sorted([d.name for d in base_dir.iterdir() if d.is_dir()])[:4]  # 4 classes pour l'exemple

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for i, cls in enumerate(classes):
        class_path = base_dir / cls
        images = list(class_path.glob("*.png"))[:1]  # Première image de chaque classe

        if images:
            image = cv2.imread(str(images[0]))
            if image is not None:
                # Afficher l'image originale avec le zoning
                ax1 = axes[0, i]
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ax1.imshow(image_rgb)

                # Dessiner les lignes de zoning
                height, width = image.shape[:2]
                zone_height = height // classifier.m_zones
                zone_width = width // classifier.n_zones

                # Lignes horizontales
                for j in range(1, classifier.m_zones):
                    y = j * zone_height
                    ax1.axhline(y=y, color='red', linestyle='-', alpha=0.7, linewidth=1)

                # Lignes verticales
                for j in range(1, classifier.n_zones):
                    x = j * zone_width
                    ax1.axvline(x=x, color='red', linestyle='-', alpha=0.7, linewidth=1)

                ax1.set_title(f"Zoning {cls}\n({classifier.n_zones}x{classifier.m_zones})")
                ax1.axis('off')

                # Afficher les densités
                ax2 = axes[1, i]
                densities = classifier.extract_densities(image)

                # Remettre en forme la matrice de densités
                density_matrix = densities.reshape(classifier.m_zones, classifier.n_zones)

                im = ax2.imshow(density_matrix, cmap='viridis', aspect='equal')
                ax2.set_title(f"Densités {cls}")

                # Ajouter les valeurs dans les cases
                for y in range(density_matrix.shape[0]):
                    for x in range(density_matrix.shape[1]):
                        ax2.text(x, y, f'{density_matrix[y, x]:.2f}',
                                 ha='center', va='center', color='white' if density_matrix[y, x] > 0.5 else 'black',
                                 fontsize=8)

                ax2.set_xticks(range(classifier.n_zones))
                ax2.set_yticks(range(classifier.m_zones))
                ax2.set_xticklabels(range(1, classifier.n_zones + 1))
                ax2.set_yticklabels(range(1, classifier.m_zones + 1))

    plt.tight_layout()

    # Sauvegarder le graphique
    if results_dir:
        plot_path = results_dir / 'visualisation_zoning.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"🖼️  Graphique du zoning sauvegardé: {plot_path}")

    plt.show()


def tester_parametres_k(train_path, test_path, n_zones=5, m_zones=5, k_values=[1, 3, 5, 7, 9]):
    """
    Teste différentes valeurs de K pour trouver la meilleure
    """
    print("\n🔬 TEST DES PARAMÈTRES K")
    print("=" * 40)

    results = []

    for k in k_values:
        print(f"\n🧪 Test avec K = {k}")
        classifier = DensityClassifier(n_zones=n_zones, m_zones=m_zones, k=k)
        classifier.setup_results_directory(f"test_k_{k}")
        classifier.train(train_path)
        accuracy, _, _ = classifier.evaluate(test_path)
        results.append((k, accuracy))

        print(f"   ✅ K={k} → Accuracy: {accuracy:.3f}")

    # Afficher le graphique des résultats
    k_values_plot = [r[0] for r in results]
    accuracies = [r[1] for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(k_values_plot, accuracies, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Valeur de K')
    plt.ylabel('Accuracy')
    plt.title('Influence du paramètre K sur les performances')
    plt.grid(True, alpha=0.3)

    # Annoter le meilleur résultat
    best_idx = np.argmax(accuracies)
    best_k = k_values_plot[best_idx]
    best_acc = accuracies[best_idx]
    plt.annotate(f'Meilleur: K={best_k}\nAccuracy={best_acc:.3f}',
                 xy=(best_k, best_acc), xytext=(best_k + 1, best_acc - 0.05),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

    plt.tight_layout()
    plt.show()

    print(f"\n🎯 Meilleur paramètre K: {best_k} (Accuracy: {best_acc:.3f})")
    return best_k


def generer_rapport_final(results_dir, accuracy, detailed_results, parametres):
    """
    Génère un rapport final résumant l'expérience
    """
    if not results_dir:
        return

    rapport_path = results_dir / 'rapport_final.txt'

    with open(rapport_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("RAPPORT FINAL - TP2 DENSITÉS ET KPPV\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Date de l'expérience: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("PARAMÈTRES DU CLASSIFIEUR:\n")
        f.write(f"- Zones verticales (n): {parametres['n_zones']}\n")
        f.write(f"- Zones horizontales (m): {parametres['m_zones']}\n")
        f.write(f"- Dimension du vecteur: {parametres['n_zones'] * parametres['m_zones']}\n")
        f.write(f"- Nombre de voisins (K): {parametres['k']}\n\n")

        f.write(f"Performance globale: {accuracy:.3f} ({accuracy * 100:.1f}%)\n\n")

        correct = sum(1 for r in detailed_results if r['correct'])
        total = len(detailed_results)
        f.write(f"Résultats détaillés:\n")
        f.write(f"- Images testées: {total}\n")
        f.write(f"- Prédictions correctes: {correct}\n")
        f.write(f"- Prédictions incorrectes: {total - correct}\n\n")

        f.write("Fichiers générés:\n")
        for file_path in results_dir.iterdir():
            f.write(f"- {file_path.name}\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("FIN DU RAPPORT\n")
        f.write("=" * 60 + "\n")

    print(f"📄 Rapport final généré: {rapport_path}")


def main():
    """
    Fonction principale pour exécuter le TP2
    """
    print("🎬 TP2 - CLASSIFIEUR PAR DENSITÉS ET K PLUS PROCHES VOISINS")
    print("=" * 70)

    # Chemins des datasets
    train_path = "CCPD_Dataset_preproc/train"
    test_path = "CCPD_Dataset_preproc/test"

    # Vérifier que les dossiers existent
    if not Path(train_path).exists():
        print(f"❌ Erreur: Le dossier {train_path} n'existe pas!")
        return

    if not Path(test_path).exists():
        print(f"❌ Erreur: Le dossier {test_path} n'existe pas!")
        return

    # Demander les paramètres à l'utilisateur
    print("\n🔧 PARAMÉTRAGE DU CLASSIFIEUR")
    print("-" * 30)

    try:
        n_zones = int(input("Nombre de zones verticales (n) [5]: ") or "5")
        m_zones = int(input("Nombre de zones horizontales (m) [5]: ") or "5")
        k = int(input("Nombre de voisins (K) [5]: ") or "5")
    except ValueError:
        print("❌ Valeurs invalides, utilisation des valeurs par défaut")
        n_zones, m_zones, k = 5, 5, 5

    # Option pour tester différents K
    tester_k = input("\nVoulez-vous tester différentes valeurs de K? (o/n) [n]: ").lower().strip()

    if tester_k == 'o' or tester_k == 'oui':
        k_values = [1, 3, 5, 7, 9]
        best_k = tester_parametres_k(train_path, test_path, n_zones, m_zones, k_values)
        k = best_k
        print(f"\n🎯 Utilisation du meilleur K: {k}")

    # Initialiser le classifieur
    classifier = DensityClassifier(n_zones=n_zones, m_zones=m_zones, k=k)

    # Créer le dossier de résultats
    results_dir = classifier.setup_results_directory()

    # Phase d'apprentissage
    classifier.train(train_path)

    # Visualiser le zoning (optionnel)
    visualiser_zoning(classifier, results_dir)

    # Phase d'évaluation
    accuracy, probabilities, detailed_results = classifier.evaluate(test_path)

    # Sauvegarder le modèle
    classifier.save_model()

    # Générer le rapport final
    parametres = {'n_zones': n_zones, 'm_zones': m_zones, 'k': k}
    generer_rapport_final(results_dir, accuracy, detailed_results, parametres)

    print(f"\n✅ TP2 TERMINÉ!")
    print(f"📊 Performance: {accuracy * 100:.1f}%")
    print(f"🔍 Paramètres: {n_zones}x{m_zones} zones, K={k}")
    print(f"💾 Tous les résultats sont sauvegardés dans: {results_dir}")
    print(f"\n📂 Contenu du dossier de résultats:")
    for file_path in results_dir.iterdir():
        print(f"   - {file_path.name}")


if __name__ == "__main__":
    main()