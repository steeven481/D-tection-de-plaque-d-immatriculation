import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import csv
import json
from datetime import datetime


class ProfilClassifier:
    """
    Classifieur par profils et distance euclidienne minimum
    """

    def __init__(self, d=10):
        """
        Args:
            d (int): Dimension du vecteur caractéristique (d/2 pour profil gauche, d/2 pour droit)
        """
        self.d = d
        self.num_points = d // 2  # Points par profil
        self.centers = {}  # Centres des classes
        self.classes = []  # Liste des classes (0-9, A-Z)
        self.results_dir = None  # Dossier pour sauvegarder les résultats

    def setup_results_directory(self, base_dir="results_tp1"):
        """
        Crée le dossier de résultats avec timestamp
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = Path(f"{base_dir}_{timestamp}")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 Dossier de résultats créé: {self.results_dir}")
        return self.results_dir

    def extract_profiles(self, image):
        """
        Extrait les profils gauche et droit d'une image de caractère

        Args:
            image: Image binarisée du caractère

        Returns:
            vector: Vecteur caractéristique normalisé de dimension d
        """
        # S'assurer que l'image est en niveaux de gris
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Binariser l'image (au cas où)
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

        height, width = binary.shape
        profile_gauche = []
        profile_droit = []

        # Sélectionner des lignes uniformément réparties
        step = height / (self.num_points + 1)
        lines_positions = [int(step * (i + 1)) for i in range(self.num_points)]

        for line_idx in lines_positions:
            line = binary[line_idx, :]

            # Profil gauche: distance depuis la gauche jusqu'au premier pixel du caractère
            gauche_distance = width  # Initialiser à la largeur max
            for x in range(width):
                if line[x] > 0:  # Pixel du caractère (blanc)
                    gauche_distance = x
                    break

            # Profil droit: distance depuis la droite jusqu'au premier pixel du caractère
            droit_distance = width  # Initialiser à la largeur max
            for x in range(width - 1, -1, -1):
                if line[x] > 0:  # Pixel du caractère (blanc)
                    droit_distance = width - 1 - x
                    break

            profile_gauche.append(gauche_distance)
            profile_droit.append(droit_distance)

        # Normaliser par la largeur de l'image
        profile_gauche_norm = [d / width for d in profile_gauche]
        profile_droit_norm = [d / width for d in profile_droit]

        # Concaténer les deux profils
        vector = np.array(profile_gauche_norm + profile_droit_norm)

        return vector

    def train(self, train_path):
        """
        Phase d'apprentissage: calcule les centres de chaque classe

        Args:
            train_path: Chemin vers le dataset d'apprentissage
        """
        print("🎓 PHASE D'APPRENTISSAGE")
        print("=" * 50)

        base_dir = Path(train_path)
        self.classes = sorted([d.name for d in base_dir.iterdir() if d.is_dir()])

        all_vectors = {cls: [] for cls in self.classes}

        # Parcourir toutes les classes et images
        for cls in self.classes:
            print(f"📁 Traitement de la classe: {cls}")
            class_path = base_dir / cls

            image_files = []
            for ext in ['*.png', '*.jpg', '*.jpeg']:
                image_files.extend(class_path.glob(ext))
                image_files.extend(class_path.glob(ext.upper()))

            for img_path in image_files:
                try:
                    image = cv2.imread(str(img_path))
                    if image is not None:
                        vector = self.extract_profiles(image)
                        all_vectors[cls].append(vector)
                except Exception as e:
                    print(f"   ❌ Erreur avec {img_path.name}: {e}")

            print(f"   ✅ {len(all_vectors[cls])} vecteurs extraits")

        # Calculer les centres de classe (moyenne des vecteurs)
        print("\n📊 Calcul des centres de classe...")
        for cls in self.classes:
            if all_vectors[cls]:
                self.centers[cls] = np.mean(all_vectors[cls], axis=0)
                print(f"   📍 Centre {cls}: {len(self.centers[cls])} dimensions")

        print(f"\n🎯 Apprentissage terminé! {len(self.centers)} classes apprises")

        # Sauvegarder les statistiques d'apprentissage
        self.save_training_stats(all_vectors)

    def save_training_stats(self, all_vectors):
        """
        Sauvegarde les statistiques de l'apprentissage
        """
        if not self.results_dir:
            return

        stats = {
            'date_entrainement': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'dimension_vecteur': self.d,
            'points_par_profil': self.num_points,
            'nombre_classes': len(self.classes),
            'statistiques_par_classe': {}
        }

        for cls in self.classes:
            stats['statistiques_par_classe'][cls] = {
                'nombre_vecteurs': len(all_vectors[cls]),
                'dimension_centre': len(self.centers[cls]) if cls in self.centers else 0
            }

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

    def predict_proba(self, image):
        """
        Calcule les probabilités a posteriori pour une image

        Args:
            image: Image à classifier

        Returns:
            dict: Probabilités pour chaque classe
        """
        vector = self.extract_profiles(image)
        distances = {}

        # Calculer les distances à chaque centre de classe
        for cls, center in self.centers.items():
            dist = self.euclidean_distance(vector, center)
            distances[cls] = dist

        # Convertir les distances en probabilités (formule du TP)
        # p(Ci/x) = exp(-dist(x,wi)) / sum(exp(-dist(x,wj)))
        exp_distances = [np.exp(-dist) for dist in distances.values()]
        total = sum(exp_distances)

        probabilities = {}
        for i, cls in enumerate(distances.keys()):
            probabilities[cls] = exp_distances[i] / total if total > 0 else 0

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
        print("\n🧪 PHASE D'ÉVALUATION")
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

                        # Sauvegarder les probabilités pour TP2
                        prob_dict = {'image': img_path.name, 'true_class': true_class}
                        prob_dict.update(probabilities)
                        all_probabilities.append(prob_dict)

                except Exception as e:
                    print(f"   ❌ Erreur avec {img_path.name}: {e}")

        # Calcul des performances
        correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        total = len(y_true)
        accuracy = correct / total if total > 0 else 0

        print(f"\n📈 PERFORMANCES DU CLASSIFIEUR")
        print(f"🎯 Exactitude globale: {accuracy:.3f} ({accuracy * 100:.1f}%)")
        print(f"📊 Correct: {correct}/{total}")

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

        # Sauvegarder les probabilités pour TP2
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
            'performance_globale': {
                'accuracy': accuracy,
                'correct': sum(1 for r in detailed_results if r['correct']),
                'total': len(detailed_results)
            },
            'performance_par_classe': {},
            'resultats_images': detailed_results
        }

        for cls, (correct, total, acc) in class_stats.items():
            results_summary['performance_par_classe'][cls] = {
                'correct': correct,
                'total': total,
                'accuracy': acc
            }

        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, indent=2, ensure_ascii=False)

        # Sauvegarder un résumé en CSV
        csv_path = self.results_dir / 'resume_performances.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Classe', 'Correct', 'Total', 'Accuracy'])
            for cls, (correct, total, acc) in class_stats.items():
                writer.writerow([cls, correct, total, f"{acc:.3f}"])
            writer.writerow(['GLOBAL', sum(class_stats[cls][0] for cls in class_stats),
                             sum(class_stats[cls][1] for cls in class_stats), f"{accuracy:.3f}"])

        print(f"📋 Résultats détaillés sauvegardés")

    def save_probabilities(self, probabilities):
        """
        Sauvegarde les probabilités pour le TP2 en format CSV
        """
        if not probabilities:
            print("❌ Aucune probabilité à sauvegarder")
            return

        # Les clés (colonnes) sont les clés du premier dictionnaire
        fieldnames = ['image', 'true_class'] + self.classes

        if self.results_dir:
            prob_path = self.results_dir / 'probabilites_tp1.csv'
        else:
            prob_path = 'probabilites_tp1.csv'

        with open(prob_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for prob_dict in probabilities:
                writer.writerow(prob_dict)

        print(f"💾 Probabilités sauvegardées dans '{prob_path}'")

    def save_model(self, filename='classifieur_profils.pkl'):
        """
        Sauvegarde le modèle entraîné
        """
        if self.results_dir:
            model_path = self.results_dir / filename
        else:
            model_path = Path(filename)

        model_data = {
            'centers': self.centers,
            'classes': self.classes,
            'd': self.d,
            'num_points': self.num_points,
            'date_sauvegarde': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        # Sauvegarder aussi en JSON lisible (sans les centres)
        if self.results_dir:
            json_path = self.results_dir / 'modele_info.json'
            model_info = {
                'classes': self.classes,
                'dimension': self.d,
                'points_par_profil': self.num_points,
                'nombre_classes': len(self.classes),
                'date_sauvegarde': model_data['date_sauvegarde']
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)

        print(f"💾 Modèle sauvegardé dans '{model_path}'")

    def load_model(self, filename='classifieur_profils.pkl'):
        """
        Charge un modèle entraîné
        """
        model_path = Path(filename)
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.centers = data['centers']
            self.classes = data['classes']
            self.d = data['d']
            self.num_points = self.d // 2
        print(f"📂 Modèle chargé depuis '{filename}'")


def visualiser_profils(classifier, results_dir):
    """
    Fonction pour visualiser les profils sur des exemples et sauvegarder les graphiques
    """
    print("\n👁️ VISUALISATION DES PROFILS")
    print("=" * 40)

    # Prendre un exemple de chaque type de caractère
    base_path = "CCPD_Dataset_preproc/train"
    base_dir = Path(base_path)

    classes = sorted([d.name for d in base_dir.iterdir() if d.is_dir()])[:6]  # 6 classes pour l'exemple

    fig, axes = plt.subplots(2, 6, figsize=(18, 6))

    for i, cls in enumerate(classes):
        class_path = base_dir / cls
        images = list(class_path.glob("*.png"))[:1]  # Première image de chaque classe

        if images:
            image = cv2.imread(str(images[0]))
            vector = classifier.extract_profiles(image)

            # Afficher l'image originale
            ax1 = axes[0, i]
            if image is not None:
                ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax1.set_title(f"Classe: {cls}")
            ax1.axis('off')

            # Afficher les profils
            ax2 = axes[1, i]
            profiles_gauche = vector[:classifier.num_points]  # Première moitié = profil gauche
            profiles_droit = vector[classifier.num_points:]  # Seconde moitié = profil droit

            x_pos = range(1, classifier.num_points + 1)
            ax2.plot(x_pos, profiles_gauche, 'bo-', label='Profil Gauche')
            ax2.plot(x_pos, profiles_droit, 'ro-', label='Profil Droit')
            ax2.set_title(f"Profils {cls}")
            ax2.legend(fontsize=8)
            ax2.grid(True)

    plt.tight_layout()

    # Sauvegarder le graphique
    if results_dir:
        plot_path = results_dir / 'visualisation_profils.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"🖼️  Graphique des profils sauvegardé: {plot_path}")

    plt.show()


def generer_rapport_final(results_dir, accuracy, detailed_results):
    """
    Génère un rapport final résumant l'expérience
    """
    if not results_dir:
        return

    rapport_path = results_dir / 'rapport_final.txt'

    with open(rapport_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("RAPPORT FINAL - TP1 RECONNAISSANCE DE PLAQUES\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Date de l'expérience: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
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
    Fonction principale pour exécuter le TP1
    """
    print("🎬 TP1 - CLASSIFIEUR PAR PROFILS ET DISTANCE EUCLIDIENNE")
    print("=" * 60)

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

    # Initialiser le classifieur
    classifier = ProfilClassifier(d=10)  # 5 points par profil

    # Créer le dossier de résultats
    results_dir = classifier.setup_results_directory()

    # Phase d'apprentissage
    classifier.train(train_path)

    # Visualiser les profils (optionnel)
    visualiser_profils(classifier, results_dir)

    # Phase d'évaluation
    accuracy, probabilities, detailed_results = classifier.evaluate(test_path)

    # Sauvegarder le modèle
    classifier.save_model()

    # Générer le rapport final
    generer_rapport_final(results_dir, accuracy, detailed_results)

    print(f"\n✅ TP1 TERMINÉ!")
    print(f"📊 Performance: {accuracy * 100:.1f}%")
    print(f"💾 Tous les résultats sont sauvegardés dans: {results_dir}")
    print(f"\n📂 Contenu du dossier de résultats:")
    for file_path in results_dir.iterdir():
        print(f"   - {file_path.name}")


if __name__ == "__main__":
    main()