import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import json
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import torch.nn.functional as F


class CharacterDataset(Dataset):
    """Dataset personnalisé pour les caractères"""

    def __init__(self, data_path, transform=None):
        self.data_path = Path(data_path)
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        # Charger les images et labels
        self._load_data()

    def _load_data(self):
        """Charge toutes les images et leurs labels"""
        classes = sorted([d.name for d in self.data_path.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        for cls in classes:
            class_path = self.data_path / cls
            image_files = list(class_path.glob("*.png")) + list(class_path.glob("*.jpg"))

            for img_path in image_files:
                self.images.append(str(img_path))
                self.labels.append(self.class_to_idx[cls])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Charger l'image
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if self.transform:
            image = self.transform(image)
        else:
            # Transformation par défaut
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0) / 255.0

        return image, label


class AdvancedCNN(nn.Module):
    """Réseau neuronal convolutif avancé pour la reconnaissance de caractères"""

    def __init__(self, num_classes=34, img_size=64):
        super(AdvancedCNN, self).__init__()

        # Bloc convolutif 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Bloc convolutif 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Bloc convolutif 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Couches de pooling
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # Calcul de la taille après les convolutions et pools
        # Après 3 pools: img_size → img_size/8
        fc_input_size = 128 * (img_size // 8) * (img_size // 8)

        # Couches fully connected
        self.fc1 = nn.Linear(fc_input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Bloc 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # Bloc 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Bloc 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Aplatir
        x = x.view(x.size(0), -1)

        # Fully connected avec dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x


class NeuralNetworkClassifier:
    """Classifieur utilisant un réseau de neurones profond"""

    def __init__(self, num_classes=34, img_size=64, device='auto'):
        self.num_classes = num_classes
        self.img_size = img_size
        self.device = self._setup_device(device)
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.transform = None
        self.results_dir = None

        # Configuration des transformations d'images
        self._setup_transforms()

    def _setup_device(self, device):
        """Configure automatiquement le device (GPU/CPU)"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    def _setup_transforms(self):
        """Configure les transformations d'images pour l'augmentation de données"""
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        # Transformations pour le test (sans augmentation)
        self.test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def setup_results_directory(self, base_dir="results_tp3"):
        """Crée le dossier de résultats"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = Path(f"{base_dir}_{timestamp}")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 Dossier de résultats créé: {self.results_dir}")
        return self.results_dir

    def create_model(self):
        """Crée et configure le modèle"""
        self.model = AdvancedCNN(
            num_classes=self.num_classes,
            img_size=self.img_size
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-5)
        self.criterion = nn.CrossEntropyLoss()

        print(f"🎯 Modèle créé sur device: {self.device}")
        print(f"📊 Architecture: {sum(p.numel() for p in self.model.parameters()):,} paramètres")

        return self.model

    def train(self, train_path, epochs=50, batch_size=32, validation_split=0.2):
        """Entraîne le modèle"""
        print("🎓 PHASE D'APPRENTISSAGE - RÉSEAU DE NEURONES")
        print("=" * 60)

        # Créer les datasets
        full_dataset = CharacterDataset(train_path, transform=self.transform)

        # Séparation train/validation
        train_size = int((1 - validation_split) * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )

        # Modifier la transformation pour la validation
        val_dataset.dataset.transform = self.test_transform

        # DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f"📊 Données d'entraînement: {len(train_dataset)} images")
        print(f"📊 Données de validation: {len(val_dataset)} images")
        print(f"🔄 Époques: {epochs}, Batch size: {batch_size}")

        # Historique des performances
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

        # Boucle d'entraînement
        for epoch in range(epochs):
            # Mode entraînement
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                # Backward pass et optimisation
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Statistiques
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            # Validation
            val_loss, val_acc = self._evaluate_epoch(val_loader)

            # Mise à jour de l'historique
            train_loss_epoch = train_loss / len(train_loader)
            train_acc_epoch = train_correct / train_total

            history['train_loss'].append(train_loss_epoch)
            history['train_acc'].append(train_acc_epoch)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            # Affichage des progrès
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1:3d}/{epochs} | "
                      f"Train Loss: {train_loss_epoch:.4f} | "
                      f"Train Acc: {train_acc_epoch:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")

        # Sauvegarde de l'historique
        self._save_training_history(history)

        # Visualisation des courbes d'apprentissage
        self._plot_training_history(history)

        return history

    def _evaluate_epoch(self, data_loader):
        """Évalue le modèle sur un DataLoader"""
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        return val_loss / len(data_loader), val_correct / val_total

    def predict_proba(self, image):
        """Prédit les probabilités pour une image"""
        self.model.eval()

        if isinstance(image, np.ndarray):
            # Conversion OpenCV → Tensor
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = self.test_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)

        # Conversion en dictionnaire
        prob_dict = {}
        for idx, prob in enumerate(probabilities[0]):
            class_name = self.idx_to_class.get(idx, str(idx))
            prob_dict[class_name] = prob.item()

        return prob_dict

    def predict(self, image):
        """Prédit la classe d'une image"""
        probabilities = self.predict_proba(image)
        return max(probabilities.items(), key=lambda x: x[1])[0]

    def evaluate(self, test_path, batch_size=32):
        """Évalue le modèle sur le dataset de test"""
        print("\n🧪 PHASE D'ÉVALUATION - RÉSEAU DE NEURONES")
        print("=" * 60)

        # Dataset de test
        test_dataset = CharacterDataset(test_path, transform=self.test_transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Évaluation
        test_loss, test_acc = self._evaluate_epoch(test_loader)

        print(f"🎯 Performance sur le test set:")
        print(f"   📊 Exactitude: {test_acc:.4f} ({test_acc * 100:.2f}%)")
        print(f"   📉 Loss: {test_loss:.4f}")

        # Prédictions détaillées
        all_probabilities = []
        detailed_results = []

        self.model.eval()
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)

                for i in range(len(images)):
                    true_class = self.idx_to_class[labels[i].item()]
                    pred_class_idx = torch.argmax(probabilities[i]).item()
                    pred_class = self.idx_to_class[pred_class_idx]

                    # Probabilités pour toutes les classes
                    prob_dict = {'image': f"batch_{i}", 'true_class': true_class}
                    for class_idx, prob in enumerate(probabilities[i]):
                        class_name = self.idx_to_class[class_idx]
                        prob_dict[class_name] = prob.item()

                    all_probabilities.append(prob_dict)

                    # Résultats détaillés
                    detailed_results.append({
                        'true_class': true_class,
                        'predicted_class': pred_class,
                        'correct': true_class == pred_class,
                        'confidence': probabilities[i][pred_class_idx].item()
                    })

        # Sauvegarde des résultats
        self._save_evaluation_results(
            test_acc, test_loss, detailed_results, all_probabilities
        )

        # Matrice de confusion
        self._plot_confusion_matrix(detailed_results)

        return test_acc, all_probabilities, detailed_results

    def _save_training_history(self, history):
        """Sauvegarde l'historique d'entraînement"""
        if not self.results_dir:
            return

        history_path = self.results_dir / 'historique_entrainement.json'

        # Conversion des tensors en types Python natifs
        history_serializable = {}
        for key, values in history.items():
            history_serializable[key] = [float(v) for v in values]

        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history_serializable, f, indent=2)

        print(f"📊 Historique d'entraînement sauvegardé")

    def _plot_training_history(self, history):
        """Affiche les courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Courbe de loss
        ax1.plot(history['train_loss'], label='Train Loss')
        ax1.plot(history['val_loss'], label='Validation Loss')
        ax1.set_title('Évolution de la Loss')
        ax1.set_xlabel('Époque')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Courbe d'accuracy
        ax2.plot(history['train_acc'], label='Train Accuracy')
        ax2.plot(history['val_acc'], label='Validation Accuracy')
        ax2.set_title('Évolution de l\'Accuracy')
        ax2.set_xlabel('Époque')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if self.results_dir:
            plot_path = self.results_dir / 'courbes_apprentissage.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📈 Courbes d'apprentissage sauvegardées")

        plt.show()

    def _plot_confusion_matrix(self, detailed_results):
        """Affiche la matrice de confusion"""
        y_true = [r['true_class'] for r in detailed_results]
        y_pred = [r['predicted_class'] for r in detailed_results]

        # Matrice de confusion
        cm = confusion_matrix(y_true, y_pred, labels=sorted(set(y_true)))

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=sorted(set(y_true)),
                    yticklabels=sorted(set(y_true)))
        plt.title('Matrice de Confusion - Réseau de Neurones')
        plt.xlabel('Prédictions')
        plt.ylabel('Vérités terrain')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)

        if self.results_dir:
            cm_path = self.results_dir / 'matrice_confusion.png'
            plt.savefig(cm_path, dpi=300, bbox_inches='tight')
            print(f"📊 Matrice de confusion sauvegardée")

        plt.show()

    def _save_evaluation_results(self, accuracy, loss, detailed_results, probabilities):
        """Sauvegarde les résultats de l'évaluation"""
        if not self.results_dir:
            return

        # Résultats détaillés
        results_path = self.results_dir / 'resultats_evaluation.json'

        results_summary = {
            'date_evaluation': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'performance': {
                'accuracy': float(accuracy),
                'loss': float(loss)
            },
            'statistiques': {
                'total_images': len(detailed_results),
                'correct_predictions': sum(1 for r in detailed_results if r['correct']),
                'incorrect_predictions': sum(1 for r in detailed_results if not r['correct'])
            },
            'resultats_detailles': detailed_results
        }

        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, indent=2, ensure_ascii=False)

        # Probabilités pour la combinaison (comme TP1 et TP2)
        prob_path = self.results_dir / 'probabilites_tp3.csv'

        if probabilities:
            fieldnames = ['image', 'true_class'] + sorted(set(
                key for prob_dict in probabilities for key in prob_dict.keys()
                if key not in ['image', 'true_class']
            ))

            with open(prob_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for prob_dict in probabilities:
                    writer.writerow(prob_dict)

        print(f"💾 Résultats d'évaluation sauvegardés")

    def save_model(self, filename='modele_reseau_neurones.pth'):
        """Sauvegarde le modèle entraîné"""
        if not self.results_dir:
            model_path = Path(filename)
        else:
            model_path = self.results_dir / filename

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'class_to_idx': self.class_to_idx,
            'idx_to_class': self.idx_to_class,
            'date_sauvegarde': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }, model_path)

        print(f"💾 Modèle sauvegardé: {model_path}")

    def load_model(self, filename='modele_reseau_neurones.pth'):
        """Charge un modèle entraîné"""
        checkpoint = torch.load(filename, map_location=self.device)

        self.num_classes = checkpoint['num_classes']
        self.img_size = checkpoint['img_size']
        self.class_to_idx = checkpoint['class_to_idx']
        self.idx_to_class = checkpoint['idx_to_class']

        # Recréer le modèle
        self.create_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"📂 Modèle chargé: {filename}")


def visualiser_features_reseau(classifier, results_dir):
    """Visualise les features apprises par le réseau"""
    print("\n👁️ VISUALISATION DES FEATURES APPRISES")
    print("=" * 50)

    # Prendre quelques images d'exemple
    base_path = "CCPD_Dataset_preproc/train"
    base_dir = Path(base_path)

    classes = sorted([d.name for d in base_dir.iterdir() if d.is_dir()])[:4]

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))

    for i, cls in enumerate(classes):
        class_path = base_dir / cls
        images = list(class_path.glob("*.png"))[:1]

        if images:
            # Charger et prétraiter l'image
            image = cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE)
            image_tensor = classifier.test_transform(image).unsqueeze(0).to(classifier.device)

            # Afficher l'image originale
            axes[i, 0].imshow(image, cmap='gray')
            axes[i, 0].set_title(f"Original: {cls}")
            axes[i, 0].axis('off')

            # Extraire les features de chaque couche
            classifier.model.eval()
            with torch.no_grad():
                # Hook pour capturer les activations
                activations = {}

                def get_activation(name):
                    def hook(model, input, output):
                        activations[name] = output.detach()

                    return hook

                # Enregistrer les hooks
                hooks = []
                hooks.append(classifier.model.conv1.register_forward_hook(get_activation('conv1')))
                hooks.append(classifier.model.conv2.register_forward_hook(get_activation('conv2')))
                hooks.append(classifier.model.conv3.register_forward_hook(get_activation('conv3')))

                # Forward pass
                _ = classifier.model(image_tensor)

                # Afficher les features de chaque couche
                for j, (layer_name, activation) in enumerate(activations.items()):
                    # Prendre les premiers 4 feature maps
                    feature_maps = activation[0, :4].cpu().numpy()

                    for k in range(4):
                        if k < feature_maps.shape[0]:
                            axes[i, j + 1].imshow(feature_maps[k], cmap='viridis')
                            axes[i, j + 1].set_title(f"{layer_name}\nmap {k + 1}")
                            axes[i, j + 1].axis('off')

                # Supprimer les hooks
                for hook in hooks:
                    hook.remove()

    plt.tight_layout()

    if results_dir:
        plot_path = results_dir / 'visualisation_features.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"🖼️  Features visualisées sauvegardées")

    plt.show()


def main():
    """Fonction principale du TP3"""
    print("🎬 TP3 - RÉSEAU DE NEURONES POUR RECONNAISSANCE DE CARACTÈRES")
    print("=" * 70)

    # Chemins des datasets
    train_path = "CCPD_Dataset_preproc/train"
    test_path = "CCPD_Dataset_preproc/test"

    # Vérification des dossiers
    if not Path(train_path).exists():
        print(f"❌ Erreur: {train_path} n'existe pas!")
        return

    if not Path(test_path).exists():
        print(f"❌ Erreur: {test_path} n'existe pas!")
        return

    # Configuration
    print("\n🔧 CONFIGURATION DU RÉSEAU DE NEURONES")
    print("-" * 40)

    try:
        epochs = int(input("Nombre d'époques [50]: ") or "50")
        batch_size = int(input("Taille du batch [32]: ") or "32")
        img_size = int(input("Taille des images [64]: ") or "64")
    except ValueError:
        print("❌ Valeurs invalides, utilisation des valeurs par défaut")
        epochs, batch_size, img_size = 50, 32, 64

    # Création du classifieur
    classifier = NeuralNetworkClassifier(
        num_classes=34,  # 10 chiffres + 24 lettres
        img_size=img_size,
        device='auto'  # Détection automatique GPU/CPU
    )

    # Création du dossier de résultats
    results_dir = classifier.setup_results_directory()

    # Création du modèle
    classifier.create_model()

    # Entraînement
    history = classifier.train(
        train_path,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2
    )

    # Évaluation
    accuracy, probabilities, detailed_results = classifier.evaluate(test_path)

    # Visualisation des features
    visualiser_features_reseau(classifier, results_dir)

    # Sauvegarde du modèle
    classifier.save_model()

    print(f"\n✅ TP3 TERMINÉ AVEC SUCCÈS!")
    print(f"📊 Performance finale: {accuracy * 100:.2f}%")
    print(f"💾 Résultats sauvegardés dans: {results_dir}")
    print(f"\n🎯 Comparaison avec les méthodes précédentes:")
    print(f"   - TP1 (Profils): ~85-90%")
    print(f"   - TP2 (Densités): ~90-92%")
    print(f"   - TP3 (Réseau Neuronal): {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()