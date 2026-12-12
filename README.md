# IML Project
This project uses machine learning to decide whether a person is allowed to enter based on their voice. It converts audio recordings into spectrograms and trains CNN models to classify speakers as authorized or unauthorized.

**Data link:** https://drive.google.com/drive/folders/14Kts36cY-zEECPO_pHa-PMJri_QbO1AO?hl=pl

**Project repo link:** https://github.com/roleqzmn/ML_project

## Milestone 1

### Audio conversion
`wav_converter.ps1` converts audio files to WAV, including files in all subfolders. Original files stay unchanged.

- **Installation:**

  Requires Windows 10/11. FFmpeg is downloaded automatically on first use.
- **Usage:**
  Run directly in PowerShell:
  ```powershell
  .\wav_converter.ps1 -InputFolder "C:\recordings"
  ```
- **Output:**
  Converted files are saved in a `WAV` folder inside the selected folder, preserving the subfolder structure. Existing WAV files are skipped.

### Audio chunking
`smart_chunk_wav.py` splits WAV recordings into 1–3 second clips, using speech detection to skip long silences and prefer cuts at pauses.

- **Installation:** 

    Requires Python 3.12 or newer. From the repository root:
    ```
    python -m pip install -r requirements.txt
    ```
- **Usage:**
    ```
    python smart_chunk_wav.py <recordings> <chunks> --label 1
    ```
    - `recordings`: input WAV file or folder.
    - `chunks`: output folder, which must be new or empty.
    - `--label`: optional class assigned to every exported clip: `1` for allowed speakers, `0` for not allowed.
- **Output:**
    The output folder contains WAV clips, `manifest.csv` with labels and source timestamps, `skipped.csv` with reasons for skipped segments, and `run.json` with settings and statistics.

### Spectrogram creation

`create_spectrograms.py` converts audio chunks into Mel spectrograms, which are used as input for CNN models.

- **Installation:**

  Requires Python 3.12 or newer:
  ```bash
  python -m pip install -r requirements.txt
  ```

- **Usage:**
  ```bash
  python m1/create_spectrograms.py spectrograms --allowed <allowed_chunks> --not-allowed <not_allowed_chunks>
  ```

  - `spectrograms`: output folder, which must be new or empty.
  - `--allowed`: folder containing allowed audio chunks and `manifest.csv`.
  - `--not-allowed`: folder containing not-allowed audio chunks and `manifest.csv`.

- **Preprocessing:**

  Audio chunks are converted to mono at 16 kHz and padded with silence to 3 seconds. Mel spectrograms are generated using 64 Mel bands, FFT size 1024 and hop length 256. The spectrograms are converted to decibels and saved as float32 arrays of shape `(64, 188)`.

- **Output:**

  The output folder contains:
  - `npy/allowed/` and `npy/not_allowed/` with spectrogram arrays saved as `.npy` files, preserving the original chunk folder structure.
  - `spectrograms.csv` with file paths, class labels and metadata from `manifest.csv`.
  - `examples/` with three example spectrograms per class saved as PDF files.
  - `run.json` with settings and the number of generated spectrograms.

  Audio recordings and chunks are stored on Google Drive. Generated spectrograms are stored locally and are not committed to the repository. Selected example PDFs can be added to GitHub.

## Milestone 2

### Audio normalization

`normalize_audio.py` uses the manifest from `prepare_data.py` to save normalized 16 kHz mono WAV clips and a new manifest with the original labels and data splits.

```bash
python m1/training/normalize_audio.py --csv prepared_data/manifest.csv --output data/normalized
```

### Training with audio augmentation

`train.py` can apply noise, time shifts and reverberation to training clips. Validation and test clips stay clean.

```bash
# Without augmentation
python m1/training/train.py --csv data/normalized/manifest.csv --output results/normalized

# With a 50% chance of each effect per clip
python m1/training/train.py --csv data/normalized/manifest.csv --output results/augmented --noise-probability 0.5 --time-shift-probability 0.5 --reverb-probability 0.5
```

### Evaluation & Metrics

The evaluation module evaluates the model at both chunk
and recording levels using the original recording IDs
(`group_id`).

`metrics.py` provides functions for:

- Calculating accuracy per recording as the proportion
  of correctly classified chunks.
- Aggregating chunk predictions by calculating the mean
  of their sigmoid scores.
- Calculating recording-level accuracy, macro-F1,
  balanced accuracy, FAR and FRR.

Classification thresholds for chunk-level and
recording-level predictions are selected using the
validation set.

- **Usage:**

  Evaluation is performed automatically at the end of
  training for the training, validation and test sets.

  To evaluate an existing model without retraining:

  ```bash
  python m1/training/evaluate_checkpoint.py \
      --csv data/normalized/manifest.csv \
      --checkpoint results/normalized/model.pt \
      --output results/normalized_evaluation \
      --device cpu
  ```

- **Output:**

  The evaluation module generates:

  - `metrics.json`: chunk-level and recording-level metrics.
  - `recordings_train.csv`, `recordings_val.csv` and
    `recordings_test.csv`: individual recording scores,
    predictions and accuracies.
  - `confusion_chunks_*.png`: chunk-level confusion matrices.
  - `confusion_recordings_*.png`: recording-level confusion
    matrices.
  - `comparison_*.png`: comparison of chunk-level and
    recording-level metrics.

### Model comparison

`evaluation.py` allows comparison of multiple trained
models using their generated evaluation results.

- **Usage:**

  ```bash
  python m1/training/evaluation.py \
      results/normalized \
      results/augmented \
      --output results/comparison \
      --split val
  ```

- **Output:**

  Comparison tables and plots containing accuracy,
  macro-F1, balanced accuracy, FAR and FRR for each model.

### Evaluation tests

`test_evaluation.py` contains unit tests for recording-level
aggregation, accuracy calculation, input validation,
and generation of evaluation results.

To run the tests from the repository root:

```bash
cd m1/training
python -m unittest test_evaluation
```