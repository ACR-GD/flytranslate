# FlyTranslate

**Author:** [Antoine Clerc-Renaud](https://github.com/ACR-GD)  
**Repository:** [github.com/ACR-GD/flytranslate](https://github.com/ACR-GD/flytranslate)

**FlyTranslate** captures a region of the screen on macOS, runs **Japanese** OCR, and shows a **translation** overlay — useful for windowed or fullscreen games and visual novels.

| Mode | What it does |
|------|----------------|
| **Online** | Translation over the Internet (via [deep-translator](https://github.com/nidhaloff/deep-translator), Google-style). |
| **Offline** | Local **CTranslate2** model (no PyTorch), after a one-time conversion on your machine. |
| **Combined** (default) | **Online first**, then **offline** if online translation fails (similar to a “quality online → local fallback” cascade). |

> **Disclaimer**: experimental tool. Follow the terms of the translation services you use and respect the rights of the content you capture.

## Requirements

- Recent **macOS** (tested in practice on Apple Silicon / Intel with Python 3.9+).
- **Python 3.9+** ([python.org](https://www.python.org/downloads/) or a version manager).
- **Internet** for online translation and, the first time, to download the Hugging Face tokenizer if it is not bundled with your CT2 folder.

## Install (from source)

1. **Clone** the repository or download the archive, then open a terminal in the project folder.

2. **Create a virtual environment** (recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Screen Recording**: allow the app you use to run FlyTranslate:  
   **System Settings → Privacy & Security → Screen & System Audio Recording** — enable **Terminal** (or **Python**, or **FlyTranslate** if you use the `.app` bundle).

## Run

```bash
source .venv/bin/activate
python app.py
```

A status / help window appears: keep game dialogue inside the **capture region** (see calibration below).

### Lite build (online translation only)

Fewer dependencies, no CTranslate2:

```bash
pip install -r requirements-lite.txt
python app_lite.py
```

## Translation modes

Edit **`config.py`** and set **`translation_backend`**:

| Value | Behavior |
|-------|----------|
| `both_online_first` | **Default**: online first, offline on failure. |
| `online` | Online only. |
| `offline` | CTranslate2 only (local model required). |
| `both` | Offline first, then online if needed. |

Source / target languages: **`translation_source_lang`** and **`translation_target_lang`**.

## Offline translation (CTranslate2)

1. In your venv, ensure the converter is available (usually ships with `ctranslate2`):

   ```bash
   pip install ctranslate2
   ```

2. **Convert** a compatible model (example ja → en) into a local folder:

   ```bash
   ct2-transformers-converter --model Helsinki-NLP/opus-mt-ja-en \
     --output_dir models/opus-mt-ja-en-ct2 --quantization int8
   ```

3. The folder must contain at least **`model.bin`**. Normally **`tokenizer.json`** is copied too; otherwise the app may **download** it from the Hub once (network required), unless **`offline_hf_local_files_only = True`** in `config.py` — then place **`tokenizer.json`** in the same folder yourself.

4. Point **`offline_ct2_model_dir`** in `config.py` at that folder if needed.

## Calibrate the capture region

```bash
source .venv/bin/activate
python calibrate_capture.py
```

- Drag and resize the frame over the game's text area.  
- **Enter**: save to `capture_region.json`.  
- **Esc**: quit without saving.

## Optional JMdict dictionary

For word-level glosses (not full-sentence translation), enable **`use_dictionary`** in `config.py` and provide a SQLite database (see `import_jmdict.py` and the expected schema: column **`gloss`**). Older imports used **`gloss_fr`**; re-run the importer or migrate the column. Large **`db/*.db`** files and XML dumps are **not** committed to GitHub — build them locally.

## Custom glossary

Edit **`data/custom_terms.tsv`** (one line: `japanese_term<TAB>translation`).

## Build macOS apps (.app)

For developers who already have the correct packages in their venv:

```bash
source .venv/bin/activate
./build_macos_app.sh
```

Typical output under **`dist/`**:

- `FlyTranslate.app` — full app (behavior from `config.py`).  
- `FlyTranslateLite.app` — online only.  
- `FlyTranslateCalib.app` — calibration helper.

The **`build/`** and **`dist/`** folders are not pushed to GitHub (see `.gitignore`).

## Troubleshooting

- **Black capture / no text**: check **Screen Recording** permission and that the capture box covers the Japanese dialogue.  
- **Offline fails**: check `model.bin`, install `ctranslate2` + `tokenizers` + `huggingface_hub`, verify paths in `config.py`.  
- **Low RAM**: use `low_memory_mode`, lower `offline_max_input_tokens`, raise `offline_unload_after_s`.

## License

This project is under the **MIT License** — see [`LICENSE`](LICENSE).

Third-party dependencies (PyQt6, ocrmac, CTranslate2, etc.) remain under **their** respective licenses.

## Contributing

Issues and pull requests are welcome. Do not commit large binaries (models, JMdict databases, build artifacts): **`.gitignore`** is set up for that.
