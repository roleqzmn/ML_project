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

### CNN variants

All models convert 2 s of 16 kHz mono audio to a standardized 64 × 201 log-Mel spectrogram.
The baseline uses three 3 × 3 convolution blocks with 16, 32 and 64 channels.
Each block ends with 2 × 2 max pooling. Adaptive average pooling to 4 × 1 feeds a
64-unit hidden layer and a single output logit.

| Run | Arguments for `train.py` | Architecture |
| --- | --- | --- |
| E0 | `--model baseline` | Original CNN without batch normalization (BN) or dropout. |
| E1 | `--model improved --batch-norm before --dropout 0` | BN before each convolutional ReLU. |
| E2 | `--model improved --batch-norm after --dropout 0` | BN after each convolutional ReLU. |
| E3 | `--model improved --batch-norm none --dropout 0.3` | Dropout after the hidden classifier ReLU. |
| E4 | `--model improved --batch-norm before --dropout 0.3` | E1 with classifier dropout. |
| E5 | `--model improved --batch-norm after --dropout 0.3` | E2 with classifier dropout. |
| E6 | `--model deep --variant standard` | Adds a fourth block with 128 channels to E4. |
| E7 | `--model deep --variant double` | Two convolutions per E4 block, with three pooling steps. |
| E8 | `--model deep --variant wide` | Doubles E4 block widths to 32, 64 and 128 channels. |
| E9 | `--model residual` | Adds a skip connection across both convolutions in each E7 block. |

DeepCNN and ResidualCNN use BN before ReLU and classifier dropout of 0.3 by default.
E9 adds the block input to the second convolution's normalized output before the final ReLU.
Zero-padding the shortcut along the channel axis keeps E7 and E9 at 88,753 trainable parameters each.
Use the same manifest and a separate output directory for each run.

```bash
python m1/training/train.py --csv data/normalized/manifest.csv --model deep --variant double --output results/E7
python m1/training/train.py --csv data/normalized/manifest.csv --model residual --output results/E9
```

### Optimizers

The default is Adam with `--lr 0.001` and no weight decay. SGD accepts `--momentum` (default 0).
Adam adds the L2 penalty to the gradient. AdamW applies weight decay separately (default 0.01).
The saved `settings.json` records the effective values.

Use `--model improved` (E4) for all runs below and keep the data, seed and training budget fixed.

| Run | Additional arguments | Comparison |
| --- | --- | --- |
| E10 | `--optimizer sgd` | Plain SGD vs Adam (E4) at the same learning rate |
| E11 | `--optimizer sgd --momentum 0.9` | Momentum vs E10 |
| E12 | `--optimizer adam --weight-decay 0.01` | L2 penalty vs E4 |
| E13 | `--optimizer adamw --weight-decay 0.01` | Decoupled decay vs E12 at the same coefficient |
| E14 | `--optimizer sgd --momentum 0.9 --lr 0.01` | Larger learning rate vs E11 |

### Learning rate schedules and early stopping

E4 uses Adam at a fixed learning rate of 0.001 for 20 epochs. Add these flags to the E4 command.

| Run | Additional arguments | Behavior |
| --- | --- | --- |
| E15 | `--scheduler plateau` | Halve the rate after three consecutive epochs without a higher validation macro-F1. |
| E16 | `--scheduler cosine` | Follow a cosine curve toward zero over the planned epochs. |
| E17 | `--early-stop-patience 6` | Stop after six consecutive epochs without a higher validation macro-F1. |
| E18 | `--scheduler plateau --early-stop-patience 6` | Give the reduced rate three epochs to improve the score before stopping. |

Both features are off by default. The `lr` column in `history.csv` records the rate used each epoch.
Final evaluation loads the checkpoint with the highest chunk-level validation macro-F1.
The loss-based overfitting warning is independent of early stopping.

### Hidden activations and initialization

Use E4 (`--model improved`) for this grid. DeepCNN and ResidualCNN support the same options.
The baseline keeps ReLU and PyTorch defaults.

| `--activation` | `--init default` | `--init xavier` | `--init he` |
| --- | --- | --- | --- |
| `relu` | E4 | E19 | E20 |
| `leaky_relu` | E21 | E22 | E23 |
| `sigmoid` | E24 | E25 | E26 |

The activation applies to convolution blocks and the hidden classifier layer. LeakyReLU uses a
negative slope of 0.01. Xavier uniform (gain 1) and He uniform (fan-in, ReLU gain) change only
hidden convolution and linear weights. Biases, BatchNorm parameters and the final logit layer
keep their original initialization. A fixed gain within each column isolates the activation change.

```bash
python m1/training/train.py --csv data/normalized/manifest.csv --model improved --activation leaky_relu --init he --output results/E23
```

### Running experiments

Run from the repository root with the same three-split manifest for every experiment.
The runner checks the manifest and passes `--skip-test` to training. It loads audio and
reports metrics only for train and validation. Use `evaluate_checkpoint.py` for the final test.

```bash
# Preview a selection without training or writing files
python m1/training/experiments.py --runs E0-E9,E13 --dry-run

# Run the architecture comparison
python m1/training/experiments.py --csv data/normalized/manifest.csv --runs E0-E9 --workers 2

# Complete all E0-E26 runs, skipping finished experiments
python m1/training/experiments.py --csv data/normalized/manifest.csv --workers 2
```

Each run has its own folder under `results/experiments`. The runner updates `summary.csv`
after each run with elapsed seconds, epochs, first overfitting warning and validation
metrics for chunks and recordings. Keep `series.json` to resume. An interrupted run
restarts at epoch 1. Use a fresh `--output` directory if the manifest, audio, training
code or shared settings change. The runner checks the manifest hash but does not hash audio.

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

  By default, train.py runs evaluation at the end of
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

## Demo

`demo/` runs locally on the CPU. The repository includes a trained M1 model at `m1/training/results_m1/model.pt`. You can try it without downloading the dataset or training a model.

### First run on Windows

Open PowerShell in the repository root, the folder containing `requirements-demo.txt`. Use 64-bit Python 3.11. If `python --version` reports that pyenv-win has no active version, replace the first command below with `& "$HOME\.pyenv\pyenv-win\versions\3.11.9\python.exe" -m venv .venv` for an installed Python 3.11.9.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

FFmpeg comes with `imageio-ffmpeg`. No GPU or separate FFmpeg installation is required.

### Start the server

Run this command from the repository root after setup and each time you restart the demo.

```powershell
.\.venv\Scripts\python.exe demo/app.py --model m1/training/results_m1/model.pt
```

Keep the terminal open and go to [http://127.0.0.1:8000](http://127.0.0.1:8000). If the port is busy, append `--port 8001` and open [http://127.0.0.1:8001](http://127.0.0.1:8001). Press **Ctrl+C** in the terminal to stop the server.

On Linux or macOS, run the following from the repository root. After setup, repeat only the last command.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch torchaudio -r requirements-demo.txt
.venv/bin/python demo/app.py --model m1/training/results_m1/model.pt
```

### Check a voice

1. Choose **Start recording**, allow microphone access, speak for 5–10 seconds and click **Stop**. Alternatively, use **Upload a file** for a WAV, MP3, M4A, OGG, WEBM or FLAC recording up to 50 MB.
2. Click **Check voice**. Open **Chunk details** to inspect the scores and play the clips the CNN received.

FFmpeg converts the file to WAV. The app uses `smart_chunk_wav.py` to find 1–3 s speech chunks, normalizes each chunk with `normalize_audio()`, then center-crops or pads it to 2 s. One valid chunk is enough. If no speech is detected, the app returns no decision.

### Change the model or threshold

Replace the path after `--model` to load another project checkpoint. By default the demo accepts a recording when the mean score reaches the higher of **0.67** and the threshold stored in the checkpoint. Append `--threshold 0.75` to set an explicit cutoff for one run without modifying the model file. The page shows the active cutoff.

The original M1 cutoff of 0.4233 optimized macro-F1 on individual validation chunks. With the demo preprocessing, 0.67 was the highest cutoff in steps of 0.01 that retained all five authorized validation recordings. Higher cutoffs may reject more authorized speakers. Recheck the cutoff for each new model. The current model does not detect synthetic speech.

Browser recordings are saved as uncompressed 16-bit WAV, with the browser's noise suppression, echo cancellation and automatic gain turned off. The model is very sensitive to compression: the same synthetic voice scored 0.98 as WAV and as 192 kbit/s MP3, but 0.00 as 32 kbit/s MP3.
