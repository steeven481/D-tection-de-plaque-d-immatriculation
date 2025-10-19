# 🚗 Reconnaissance de Plaques d'Immatriculation - VA52

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![License](https://img.shields.io/badge/License-Pedagogique-yellow)

Système complet de reconnaissance de caractères pour plaques d'immatriculation utilisant différentes approches de reconnaissance de formes.

## 📋 Table des Matières

- [🎯 Aperçu du Projet](#aperçu-du-projet)
- [🏗️ Architecture](#architecture)
- [⚙️ Installation](#installation)
- [🚀 Utilisation](#utilisation)
- [🧠 Méthodologies](#méthodologies)
- [📊 Résultats](#résultats)
- [🔧 Dépannage](#dépannage)
- [📚 Documentation](#documentation)

## 🎯 Aperçu du Projet

### Objectif
Développer un système de reconnaissance de caractères évolutif passant des méthodes traditionnelles aux réseaux de neurones profonds.

### Évolution des Approches

| TP | Méthode | Précision | Complexité |
|---|---|---|---|
| **TP0** | Exploration des données | - | ⭐ |
| **TP1** | Profils + Distance Euclidienne | 85-90% | ⭐⭐ |
| **TP2** | Densités + K-PPV | 90-92% | ⭐⭐⭐ |
| **TP3** | Réseau de Neurones Convolutif | 95-98% | ⭐⭐⭐⭐⭐ |

## 🏗️ Architecture
### TPVA52/
├── 📁 CCPD_Dataset_preproc/ # Dataset principal
│ ├── 📁 train/ # 1,948 images
│ └── 📁 test/ # 487 images
├── 📁 CCPD_SubDataset/ # Images de plaques complètes
├── 🔧 tp0_explorer_dataset.py # Exploration données
├── 🔧 tp1_profils.py # Classifieur par profils
├── 🔧 tp2_densites.py # Classifieur par densités
├── 🔧 tp3_reseau_neurones.py # Réseau de neurones
├── 🔧 tensors_intro.py # Introduction Tensors
├── 🔧 autograd_intro.py # Introduction Autograd
├── 🔧 nn_intro1.py # Réseaux neurones (1)
├── 🔧 nn_intro2.py # Réseaux neurones (2)
└── 📋 README.md # Documentation


## ⚙️ Installation

### Prérequis
- **Python 3.8, 3.9, 3.10 ou 3.11** (3.13 non supporté)
- **4GB RAM** minimum
- **2GB** espace disque libre

### Installation Manuelle
- **python -m pip install --upgrade pip**
- **pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu**
- **pip install opencv-python numpy pandas scikit-learn matplotlib seaborn**
- **pip install pathlib2 Pillow tqdm**

### Installation Automatique
```bash
cd TPVA52
python install_dependencies.py
```

## 🚀 Utilisation

### TP0 - Exploration des Données
```bash
python tp0_explorer_dataset.py
```

### TP1 - Classifieur par Profils
```bash
python tp1_profils.py
```

### TP2 - Classifieur par Densités
```bash
python tp2_densites.py
```

### TP3 - Réseau de Neurones
```bash
python tp3_reseau_neurones.py
```