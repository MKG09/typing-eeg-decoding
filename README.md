# Motor Activity Around the Keystroke

Analysis code for *Motor Activity Around the Keystroke: Locating Decodable
Information in Typing EEG*.

The study asks whether the **largest** part of the scalp response to a keystroke
is also the **most informative** part. It is not. The dominant posterior
response is firmly time-locked to the keystroke yet carries no information about
which hand typed it, while the informative signal is earlier, smaller and over
the sensorimotor electrodes.

## Data

[SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL), released
with Lévy et al. (2026), *Nature Neuroscience*, under **CC BY-NC 4.0**. The data
are not redistributed here; the notebooks download what they need from Hugging
Face.

Thirty-five adults read Spanish sentences one word at a time, then typed them
from memory with no screen feedback. Ten participants, one session each,
64-channel EEG at 1000 Hz, were analysed. The MEG recordings in the same dataset
are unused.

Keystroke markers are ASCII codes, so reading them in order reconstructs the
typed text. Each session opens with the alphabet typed twice as a warm-up block,
which is trimmed by locating the last `ABCDEFGHIJKLMNOPQRSTUVWXYZ`.

## Layout

```
notebooks/
  01_preprocessing_response_and_hand_decoding.ipynb
  02_letter_decoding_models_and_evaluation.ipynb
  03_figures.ipynb
  04_revision_analyses.ipynb
src/
  config.py      settings, electrode sets, feature extraction, permutation chance
```

Notebooks were written for Google Colab with Drive mounted at
`/content/drive/MyDrive`, and cache intermediate results to
`bci_cache/` and `bci_cache/model_dev_v2/`. Colab runtimes drop often, so every
stage reloads from cache and skips work already present in its output file.
Outputs are stripped from the committed notebooks.

## Where each result comes from

| Paper | Notebook |
|---|---|
| Table 1, cohort and epoch counts | 01 |
| Figures 1 to 3, signal, spectrum, letter frequencies | 01, 03 |
| Figure 4, keystroke response and scalp maps | 01, 03 |
| Overlap correction and random-event control | 01 |
| Table 2 and Figure 5, hand decoding by window | 01 |
| C3 minus C4 motor preparation, previous-key control | 01 |
| Table 3 and Figure 6, letter decoding by window | 02 |
| Table 4 and Figure 7, model comparison | 02 |
| Figure 8, share of the letter score explained by hand | 02 |
| Figure 9, evaluation schemes | 02 |
| Table 7, per-letter performance (revision) | 04 |
| Table 6, matched posterior vs sensorimotor contrast (revision) | 04 |

## Method in brief

Three EOG channels are excluded throughout, and the two mastoids also for the
letter analysis, leaving 59 electrodes. Average reference, 0.5 to 40 Hz
band-pass, 50 Hz notch, downsampled to 250 Hz. ICA with 20 components is fitted
on a 1 Hz high-passed copy, components are selected automatically by correlation
with the EOG channels (`find_bads_eog`, with Fp1 as fallback), and the solution
is applied to the 0.5 Hz data.

Letter epochs run from 300 ms before to 500 ms after each keystroke, trimmed to
the window under analysis; epochs above 150 µV are discarded. The 15 most
frequent letters are kept. Nine features per electrode: mean, SD, min, max,
range, and delta, theta, alpha and beta power.

**Typing-hand labels are inferred from key position** under standard
touch-typing fingering, not recorded by the dataset. Mislabelling adds noise to
the class definition and depresses measured accuracy; because the same labels
are used in every window, it cannot manufacture a difference between windows.

Models: SVC (RBF, C = 1.0, balanced class weights) as the main probe, with
random forest, AdaBoost, XGBoost, logistic regression and a Riemannian
tangent-space classifier compared against it. Every setting was fixed in advance
and never tuned.

Feature standardisation is performed **inside** the cross-validation loop: the
scaler and classifier sit in one pipeline, so scaling parameters are estimated
on training folds only.

Letter decoding is evaluated leave-one-participant-out and scored with macro-F1;
hand decoding is within participant with whole sentences held out, scored with
AUC. Chance is estimated per window, model and fold by permuting labels 1,000
times and scoring against the predictions the model actually produced, not as
1/15.

## Reproducing

```bash
pip install -r requirements.txt
```

Run the notebooks in order. Stage 01 must complete before 02; 03 and 04 read the
cached results of 01 and 02. Full pipeline is several hours, dominated by the
leave-one-participant-out RBF fits.

## Licence

Code: MIT, see `LICENSE`. The SpanishBCBL dataset is **CC BY-NC 4.0** and is not
covered by that licence.

## Citation

Guzel, M. K. *Motor Activity Around the Keystroke: Locating Decodable
Information in Typing EEG.* Manuscript under review.
