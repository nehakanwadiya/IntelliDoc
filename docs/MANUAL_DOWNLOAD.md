# Manual dataset download: SROIE

IntelliDoc uses the **Scanned Receipts OCR and Information Extraction (SROIE)** dataset for LayoutLMv3 fine-tuning and evaluation. The public Hugging Face training dataset is downloaded programmatically by `python scripts/verify_dataset.py` into `data/raw/sroie/` and is not committed.

## Source

Download the public SROIE dataset from the [ICDAR 2019 Robust Reading Challenge on Scanned Receipts](https://rrc.cvc.uab.es/?ch=13) (Task 2: *Key Information Extraction*). Create an account if the challenge site requires it, then download the Task 2 training and test archives.

The canonical SROIE repository is [github.com/zzzDavid/ICDAR-2019-SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE); use it as a format reference only unless it provides the official dataset download.

## Local ICDAR test set (optional evaluation input)

The official ICDAR Task 1 & 2 test receipts are useful for final evaluation. Do not alter those files. They are not needed to download the public training split. If you want IntelliDoc's evaluation script to use them, place a copy under `data/raw/sroie/icdar_test/` with the original filenames and annotations intact.

## Restricted/manual files

Obtain the Task 2 archives containing receipt images and their annotations. For supervised training, each split needs matching:

- receipt images (`.jpg`/`.png`)
- OCR box/text files (`.txt`)
- key information entity annotations (`.txt`/`.json`)

## Extract location (only if you separately obtain official files)

Extract the downloaded archives under `data/raw/sroie/` so the repository looks like this (case differences in upstream archive names are accepted by the preparation script):

```text
data/raw/sroie/
├── train/
│   ├── img/
│   ├── box/
│   └── entities/
└── test/
    ├── img/
    ├── box/
    └── entities/          # if labels are supplied by the release
```

Do not rename individual receipt files: image, OCR, and annotation stems must match.

## Verify the download

From the repository root, run:

```bash
python scripts/prepare_data.py --verify-only
```

It checks that images, OCR boxes, and labels exist and that matching filenames are available. Once this succeeds, prepare the dataset with:

```bash
python scripts/prepare_data.py
```

The resulting normalized manifests are written to `data/processed/`; both raw and processed dataset files are ignored by Git.

## Licensing

Review and comply with the SROIE/ICDAR challenge terms before use or redistribution. Dataset licensing is separate from this project's MIT license.
