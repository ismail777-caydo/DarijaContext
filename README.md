# DarijaContext

DarijaContext est un projet éducatif de traduction contextuelle du darija marocain vers le français. L’application prend une expression en darija et un contexte de conversation facultatif, puis produit une traduction française avec un modèle mT5 entraîné pour cette tâche.

## Modèle

Le modèle de base `google/mt5-small` a été affiné par apprentissage supervisé dans Google Colab. L’expérience utilise le format d’entrée suivant :

```text
Traduire en français: {darija_text} Contexte: {context}
```

Le modèle affiné est publié sur Hugging Face : [ismailelmajdi/DarijaContext-mT5](https://huggingface.co/ismailelmajdi/DarijaContext-mT5).

L’application charge le tokenizer et le modèle depuis ce dépôt lors de la première traduction, puis les garde en cache pendant l’exécution de Streamlit. L’inférence se fait localement avec PyTorch. Aucun poids de modèle n’est nécessaire dans ce dépôt GitHub.

## Dataset et découpage

Le jeu de données de travail contient 100 exemples Darija-français avec leur contexte :

- `data/darija_dataset.csv` : les 30 exemples initiaux ;
- `data/darija_batch_001.csv` : 70 exemples supplémentaires ;
- `data/darija_dataset_merged.csv` : les 100 exemples réunis.

Le découpage expérimental est de 80 % pour l’entraînement (80 exemples), 10 % pour la validation (10) et 10 % pour le test (10). Les fichiers de découpage utilisés dans Colab ne sont pas enregistrés séparément dans ce dépôt.

Les traductions de référence sont des propositions de départ : les 100 lignes sont marquées `validated_by_human=false`. Elles ne doivent pas être présentées comme des traductions vérifiées par des annotateurs.

## Installation et lancement local

Depuis la racine du projet, dans PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Au premier lancement d’une traduction, une connexion Internet est nécessaire pour récupérer le modèle depuis Hugging Face. Les requêtes de traduction sont ensuite exécutées localement avec le modèle chargé.

## Limites

Ce modèle est expérimental. Il a été affiné sur un très petit jeu de 100 exemples dont les références ne sont pas encore validées par des humains. La couverture du darija, des variantes régionales et des contextes est donc limitée. Les traductions peuvent être imprécises ou manquer de naturel ; elles ne doivent pas être considérées comme fiables pour un usage critique.

## Structure principale

- `app.py` : interface Streamlit ;
- `src/translator.py` : chargement et inférence locale du modèle mT5 ;
- `data/` : dataset et exemples ;
- `prompts/` : consignes de traduction et d’évaluation ;
- `scripts/` : validation et fusion des fichiers CSV.
