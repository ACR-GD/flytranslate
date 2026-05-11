# FlyTranslate

**FlyTranslate** lit une zone de l’écran sur macOS, reconnaît le **japonais** (OCR), et affiche une **traduction** en surimpression — utile pour les jeux et visual novels en fenêtre ou plein écran.

| Mode | Rôle |
|------|------|
| **En ligne** | Traduction via Internet (service utilisé par [deep-translator](https://github.com/nidhaloff/deep-translator)). |
| **Hors ligne** | Modèle **CTranslate2** local (pas de PyTorch), après conversion une fois sur votre machine. |
| **Combiné** (défaut) | **Réseau d’abord**, puis repli hors ligne si la traduction en ligne échoue (comportement proche d’une cascade « qualité en ligne → local »). |

> **Avertissement** : outil expérimental. Respectez les conditions d’usage des services de traduction et les droits des contenus que vous capturez.

## Prérequis

- **macOS** récent (testé en pratique sur des versions Apple Silicon / Intel avec Python 3.9+).
- **Python 3.9 ou plus** ([python.org](https://www.python.org/downloads/) ou gestionnaire de versions).
- **Connexion Internet** pour la traduction en ligne et, la première fois, pour télécharger le tokenizer Hugging Face si besoin.

## Installation (depuis les sources)

1. **Cloner** le dépôt ou télécharger l’archive, puis ouvrir un terminal dans le dossier du projet.

2. **Créer un environnement virtuel** (recommandé) :

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Installer les dépendances** :

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Autoriser l’enregistrement de l’écran** pour le terminal ou pour l’app que vous lancez :  
   **Réglages système → Confidentialité et sécurité → Enregistrement de l’écran** — activez **Terminal** (ou **Python**, ou **FlyTranslate** si vous utilisez le `.app`).

## Lancer l’application

```bash
source .venv/bin/activate
python app.py
```

Une fenêtre d’aide / d’état s’affiche : placez le dialogue du jeu dans la **zone de capture** (réglable, voir plus bas).

### Version « légère » (traduction en ligne uniquement)

Moins de dépendances, pas de CTranslate2 :

```bash
pip install -r requirements-lite.txt
python app_lite.py
```

## Choisir le mode de traduction

Ouvrez **`config.py`** et modifiez **`translation_backend`** :

| Valeur | Comportement |
|--------|----------------|
| `both_online_first` | **Défaut** : en ligne d’abord, puis hors ligne si échec. |
| `online` | Uniquement en ligne. |
| `offline` | Uniquement CTranslate2 (modèle local obligatoire). |
| `both` | Hors ligne d’abord, puis en ligne si besoin. |

Les langues source / cible se règlent avec **`translation_source_lang`** et **`translation_target_lang`**.

## Traduction hors ligne (CTranslate2)

1. Toujours dans le venv, installez l’outil de conversion si ce n’est pas déjà fait (souvent fourni avec `ctranslate2`) :

   ```bash
   pip install ctranslate2
   ```

2. **Convertir** un modèle compatible (exemple ja → en) vers un dossier local :

   ```bash
   ct2-transformers-converter --model Helsinki-NLP/opus-mt-ja-en \
     --output_dir models/opus-mt-ja-en-ct2 --quantization int8
   ```

3. Vérifiez que le dossier contient au minimum **`model.bin`**. En principe **`tokenizer.json`** est aussi copié ; sinon, au premier lancement l’application peut le **télécharger** depuis le Hub (réseau requis une fois), sauf si vous mettez **`offline_hf_local_files_only = True`** dans `config.py` (dans ce cas, placez aussi `tokenizer.json` dans le même dossier).

4. Adaptez si besoin **`offline_ct2_model_dir`** dans `config.py` pour pointer vers ce dossier.

## Calibrer la zone de capture

```bash
source .venv/bin/activate
python calibrate_capture.py
```

- Déplacez et redimensionnez le cadre sur la zone de texte du jeu.  
- **Entrée** : enregistrer dans `capture_region.json`.  
- **Échap** : quitter sans enregistrer.

## Dictionnaire JMdict (optionnel)

Pour des glosses par mot (et non une traduction de phrase complète), vous pouvez activer **`use_dictionary`** dans `config.py` et fournir une base SQLite (voir `import_jmdict.py` et le schéma attendu dans le script). Les fichiers **`db/*.db`** et grosses sources XML ne sont **pas** versionnés sur GitHub : à générer en local.

## Glossaire personnalisé

Éditez **`data/custom_terms.tsv`** (une ligne : `terme<TAB>traduction`).

## Construire les applications macOS (.app)

Pour développeurs ou testeurs disposant déjà du venv avec les bons paquets :

```bash
source .venv/bin/activate
./build_macos_app.sh
```

Résultat typique dans **`dist/`** :

- `FlyTranslate.app` — application complète (selon `config.py`).  
- `FlyTranslateLite.app` — en ligne uniquement.  
- `FlyTranslateCalib.app` — outil de calibration.

Les dossiers **`build/`** et **`dist/`** ne sont pas poussés sur GitHub (voir `.gitignore`).

## Dépannage rapide

- **Écran noir / pas de texte** : vérifiez l’autorisation **Enregistrement de l’écran** et que la zone de capture couvre bien le texte japonais.  
- **Hors ligne ne démarre pas** : présence de `model.bin`, installation `ctranslate2` + `tokenizers` + `huggingface_hub`, chemins dans `config.py`.  
- **Pas assez de RAM** : `low_memory_mode`, réduire `offline_max_input_tokens`, augmenter `offline_unload_after_s`.

## Licence

Ce projet est sous **licence MIT** — voir le fichier [`LICENSE`](LICENSE).

Les dépendances (PyQt6, ocrmac, CTranslate2, etc.) restent soumises à **leurs** licences respectives.

## Contribution

Les retours (issues) et les correctifs (pull requests) sont les bienvenus. Ne commitez pas de gros binaires (modèles, bases JMdict, builds) : le fichier **`.gitignore`** est prévu pour cela.
