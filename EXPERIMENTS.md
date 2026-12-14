# Which CNN should make the recording-level decision?

**[E16, epoch 12](runs/E16/model.pt)** · ImprovedCNN with batch normalization before ReLU, dropout 0.3, Adam and cosine learning-rate decay.

I selected E16 on validation before running the held-out evaluation. On 957 validation recordings it accepted 4 of 5 authorized recordings and rejected all 952 unauthorized recordings. Its recording macro-F1 was **94.42%**, up **11.19 percentage points** from E0. With only five authorized recordings, a single rejection changes the false rejection rate by 20 percentage points.

[Held-out results](#held-out-results) · [Validation table](#all-saved-checkpoints-on-validation)

![Validation macro-F1 and epoch history of the selected CNN](validation_E16.png)

## How the selection worked

1. **Within each run**, the trainer kept the first epoch with the highest validation **chunk** macro-F1. It optimized the chunk threshold on validation each epoch. Only the winning weights remain available for each run.
2. **Across the 27 saved checkpoints**, I ranked models by validation **recording** macro-F1 because a recording is the unit of the final decision. The evaluator averages sigmoid scores within each source recording, then selects a separate threshold on validation. A score equal to the threshold counts as accepted.
3. **To break ties**, I used validation chunk macro-F1. I chose this secondary criterion for this analysis. E1, E2, E5, E8, E12, E16, E20, E21, E23 and E26 all made zero false acceptances and one false rejection. E16 had the strongest chunk macro-F1 in that group at **95.35%**. The next closest was E2 at **94.82%**.

The recorded history supports choosing epoch 12 by chunk macro-F1. Recording metrics were computed only for the saved checkpoint in each run, so the data cannot establish which of all 534 epochs had the highest recording macro-F1.

## What changed the decision?

| Validation checkpoint | Chunk macro-F1 | Recording macro-F1 | False accepts / 952 | False rejects / 5 |
|---|---:|---:|---:|---:|
| E0 · baseline | 93.45% | 83.23% | 3 | 1 |
| E4 · regularized CNN | 95.50% | 79.89% | 2 | 2 |
| E6 · fourth block | 94.89% | 91.61% | 2 | 0 |
| E15 / E18 · plateau | **96.37%** | 79.23% | 7 | 0 |
| **E16 · cosine** | **95.35%** | **94.42%** | **0** | **1** |

E15 and E18 recognized every authorized validation recording. All seven false acceptances were short recordings with just one or two chunks. Together they contributed only nine chunks, yet they counted as seven complete decisions. E6 had the best recording macro-F1 among checkpoints with no false rejections. E16 was preferable under the recording macro-F1 rule.

E16's one missed recording was `ken/Ken_ml2.wav`. Its mean score was 0.3200 against the recording threshold of 0.897232. It accounted for **31 of the 39** missed authorized chunks. Across all runs, 24 of 27 checkpoints rejected this same recording. The other Ken recording passed in E16 with a mean score of 0.9757. This identifies a recording worth reviewing for channel, noise and labeling issues. The scores alone cannot identify the cause.

## Why stop at epoch 12 for E16?

| Epoch | Train evaluation loss | Validation loss | Validation chunk macro-F1 | Interpretation |
|---:|---:|---:|---:|---|
| 7 | 0.01207 | 0.17302 | 93.41% | First overfitting warning |
| 9 | 0.02080 | **0.07434** | 94.65% | Lowest validation loss |
| **12** | **0.00143** | **0.13708** | **95.35%** | Saved checkpoint |
| 16 | 0.00058 | 0.20885 | 94.11% | Persistent warnings resume |
| 20 | 0.00020 | 0.25905 | 94.31% | End of training |

Loss measures confidence-weighted errors. Macro-F1 measures decisions after thresholding. From epoch 12 to 20, clean training loss fell while validation loss rose by about 89% and validation macro-F1 fell by 1.04 points. The extra updates improved the fit to training data without improving the selection metric.

The warning compares three consecutive epochs with the earlier minimum validation loss. It requires lower clean training loss and validation loss more than 1% above that reference. **21 of 27 runs** triggered it. In 16 runs the first warning preceded the winning epoch. A hard stop at the first warning would have discarded later improvements in those runs.

## Conclusions by experiment

- **E0–E5, normalization and dropout.** Batch normalization alone raised chunk macro-F1 from 93.45% to 94.46% before ReLU and 94.82% after ReLU. Dropout alone was effectively flat at 93.45%. Combining dropout with normalization before ReLU in E4 gave the best chunk result of this group. E5, with normalization after ReLU, made fewer recording errors than E4.
- **E6–E9, architecture.** E6 led this group on chunks. E8 matched the best recording score using 126,017 parameters versus 40,033 in E16. E9 added residual shortcuts to E7 at the same parameter count. It gained 0.12 points on chunks but introduced one additional false acceptance. Increasing capacity produced no consistent advantage.
- **E10–E14, optimization.** Plain SGD at 0.001 reached 88.42% chunk macro-F1. Momentum 0.9 raised this to 94.11%, and increasing the learning rate to 0.01 raised it to 94.48%. At weight decay 0.01, AdamW beat Adam on chunks by 1.49 points. Neither exceeded E4 on chunks. E12 still tied for the best recording score.
- **E15–E18, scheduling and early stopping.** Plateau decay produced the highest chunk score. Cosine decay gave the strongest tie-break result for recordings. E17 stopped after 15 epochs and reproduced E4's checkpoint predictions. E18 stopped after 19 and reproduced E15's. Their histories match their respective controls through stopping. The two early stops saved six epochs in total.
- **E19–E26, activation and initialization.** E4 with ReLU and default initialization led the nine combinations on chunks. He outperformed Xavier with ReLU. LeakyReLU ranged from 94.44% to 94.61%. Sigmoid with Xavier or He fell to about 92.5%. E26 still tied on recordings, illustrating how few distinct outcomes five positive examples can produce.

## Data and scope

The series ran from 13 December 2026 at 21:34:26 to 14 December at 04:24:57, Warsaw time. It completed **534 epochs in about 6 h 51 min** on one RTX 4060. Every run used seed 42, batches of 64 with a target 16:48 class ratio and weighted binary cross-entropy with positive weight 3. Noise, reverberation and time-shift augmentation were disabled.

| Split | Allowed chunks | Other chunks | Allowed recordings | Other recordings |
|---|---:|---:|---:|---:|
| Train | 1,178 | 19,630 | 12 | 3,011 |
| Validation | 399 | 6,287 | 5 | 952 |
| Test | 351 | 8,021 | 4 | 1,238 |

The [normalized manifest](../normalized_merged_v2/manifest.csv) and training module hashes matched [series.json](runs/series.json). All 27 training reports contained train and validation only. The split separates source recordings. Negative speakers can recur across splits. All runs used one seed and the same validation set. E4/E17 and E15/E18 also produced identical validation prediction files. The 27 runs therefore offer limited evidence about repeatability. More independent sessions, microphones and speakers would make a stronger comparison.

## Held-out results

I ran `evaluate_checkpoint.py` once for E16 on the normalized manifest with CUDA, batch size 64 and positive class weight 3. It recovered the same validation thresholds as training, **0.082785 for chunks** and **0.897232 for recordings** (rounded). The train and validation prediction CSVs were byte-identical to the original files. No thresholds or model choices were adjusted using the test results.

| Split and unit | Macro-F1 | Accuracy | Balanced accuracy | FAR | FRR | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train · chunks | 99.11% | 99.81% | 99.90% | 0.20% | 0.00% | 1,178 | 40 | 0 | 19,590 |
| Train · recordings | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 12 | 0 | 0 | 3,011 |
| Validation · chunks | 95.35% | 98.97% | 94.87% | 0.48% | 9.77% | 360 | 30 | 39 | 6,257 |
| Validation · recordings | 94.42% | 99.90% | 90.00% | 0.00% | 20.00% | 4 | 0 | 1 | 952 |
| Test · chunks | 97.02% | 99.51% | 98.11% | 0.36% | 3.42% | 339 | 29 | 12 | 7,992 |
| Test · recordings | 92.84% | 99.92% | 87.50% | 0.00% | 25.00% | 3 | 0 | 1 | 1,238 |

### E16, epoch 12 | Test decisions by recording

![E16 at epoch 12. The recording confusion matrix shows 1,238 true negatives, zero false positives, one false negative and three true positives.](evaluation_E16/confusion_recordings_test.png)

*Rows show the true class and columns show the predicted class. Each recording counts once, regardless of its duration.*

**On test, E16 accepted three of four authorized recordings and rejected all 1,238 unauthorized recordings.** This includes the one test recording from Maciek and both from Kacper. The observed recording FAR was zero, but that does not establish zero risk on new speakers. Accuracy of 99.92% obscures a 25% false rejection rate. The test set contains just four positive recordings from three people.

| Authorized test recording | Correct chunks | Mean sigmoid score | Decision |
|---|---:|---:|---|
| Bade · recording02bs | 80 / 87 | 0.8617 | Rejected |
| Karolina · voicememo1 | 87 / 92 | 0.9165 | Accepted |
| Karolina · voicememo6 | 72 / 72 | 0.9928 | Accepted |
| Ken · Ken_ml1 | 100 / 100 | 0.9755 | Accepted |

Bade's recording illustrates why 97.02% chunk macro-F1 can coexist with 92.84% recording macro-F1. Individual chunks are classified using the lower chunk threshold. The recording decision uses the mean of their continuous scores, so even 80 accepted chunks out of 87 can produce a mean below 0.8972. One unauthorized recording scored 0.8840, higher than Bade's mean. A single lower threshold could not have accepted Bade while preserving zero false acceptances on this sample.

**Next experiment.** Collect more independent positive sessions across microphones, especially for the two speakers with a missed recording on validation or test. Compare fixed-duration aggregation windows on new validation data so that short negative clips and long positive recordings contribute comparable evidence. Keep a fresh holdout for changes motivated by this test.

[Evaluation metrics](evaluation_E16/metrics.json) · [Test decisions](evaluation_E16/recordings_test.csv) · [Recording confusion matrix](evaluation_E16/confusion_recordings_test.png) · [Chunk confusion matrix](evaluation_E16/confusion_chunks_test.png)

## All saved checkpoints on validation

Macro-F1 is shown in percent. FA and FR count false acceptances and false rejections of whole recordings. The warning column gives the first flagged epoch. Configuration changes after E9 use E4 as their reference.

| Run | Configuration | Best / trained | First warning | Chunk macro-F1 | Recording macro-F1 | FA | FR |
|---|---|---:|---:|---:|---:|---:|---:|
| [E0](runs/E0/metrics.json) | Baseline | 13 / 20 | 10 | 93.45 | 83.23 | 3 | 1 |
| [E1](runs/E1/metrics.json) | BN before ReLU | 11 / 20 | 6 | 94.46 | 94.42 | 0 | 1 |
| [E2](runs/E2/metrics.json) | BN after ReLU | 19 / 20 | 7 | 94.82 | 94.42 | 0 | 1 |
| [E3](runs/E3/metrics.json) | Dropout only | 13 / 20 | 10 | 93.45 | 83.25 | 1 | 2 |
| [E4](runs/E4/metrics.json) | BN before + dropout | 9 / 20 | 12 | 95.50 | 79.89 | 2 | 2 |
| [E5](runs/E5/metrics.json) | BN after + dropout | 12 / 20 | 6 | 94.79 | 94.42 | 0 | 1 |
| [E6](runs/E6/metrics.json) | Deep standard | 13 / 20 | 5 | 94.89 | 91.61 | 2 | 0 |
| [E7](runs/E7/metrics.json) | Deep double | 2 / 20 | 6 | 94.52 | 89.95 | 1 | 1 |
| [E8](runs/E8/metrics.json) | Deep wide | 14 / 20 | 10 | 94.53 | 94.42 | 0 | 1 |
| [E9](runs/E9/metrics.json) | Residual | 13 / 20 | 8 | 94.64 | 86.28 | 2 | 1 |
| [E10](runs/E10/metrics.json) | SGD | 20 / 20 | — | 88.42 | 80.64 | 4 | 1 |
| [E11](runs/E11/metrics.json) | SGD + momentum | 17 / 20 | — | 94.11 | 89.95 | 1 | 1 |
| [E12](runs/E12/metrics.json) | Adam + weight decay | 16 / 20 | — | 92.84 | 94.42 | 0 | 1 |
| [E13](runs/E13/metrics.json) | AdamW + weight decay | 14 / 20 | 5 | 94.33 | 89.95 | 1 | 1 |
| [E14](runs/E14/metrics.json) | Momentum SGD, LR 0.01 | 11 / 20 | 6 | 94.48 | 89.95 | 1 | 1 |
| [E15](runs/E15/metrics.json) | Plateau | 13 / 20 | 16 | 96.37 | 79.23 | 7 | 0 |
| [E16](runs/E16/metrics.json) | Cosine | 12 / 20 | 7 | 95.35 | 94.42 | 0 | 1 |
| [E17](runs/E17/metrics.json) | Early stopping | 9 / 15 | 12 | 95.50 | 79.89 | 2 | 2 |
| [E18](runs/E18/metrics.json) | Plateau + early stopping | 13 / 19 | 16 | 96.37 | 79.23 | 7 | 0 |
| [E19](runs/E19/metrics.json) | ReLU / Xavier | 20 / 20 | 16 | 93.88 | 89.95 | 1 | 1 |
| [E20](runs/E20/metrics.json) | ReLU / He | 19 / 20 | 6 | 94.62 | 94.42 | 0 | 1 |
| [E21](runs/E21/metrics.json) | LeakyReLU / default | 14 / 20 | 7 | 94.61 | 94.42 | 0 | 1 |
| [E22](runs/E22/metrics.json) | LeakyReLU / Xavier | 7 / 20 | 6 | 94.55 | 83.23 | 3 | 1 |
| [E23](runs/E23/metrics.json) | LeakyReLU / He | 19 / 20 | 6 | 94.44 | 94.42 | 0 | 1 |
| [E24](runs/E24/metrics.json) | Sigmoid / default | 11 / 20 | — | 94.03 | 83.23 | 3 | 1 |
| [E25](runs/E25/metrics.json) | Sigmoid / Xavier | 16 / 20 | — | 92.52 | 86.28 | 2 | 1 |
| [E26](runs/E26/metrics.json) | Sigmoid / He | 17 / 20 | — | 92.51 | 94.42 | 0 | 1 |

[Raw summary](runs/summary.csv) · [E16 history](runs/E16/history.csv) · [Validation decisions](runs/E16/recordings_val.csv) · [Training log](training.log)
