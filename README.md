# Smartphone-based detection of depressive symptoms from five daily spoken words in active-duty police officers: development and internal validation study

Public release of the analysis code for the manuscript above.

The repository supports reproduction of the reported analyses. It does not include the study data or the full curated Korean lexical resource (see "What is not included").

## What is included

- `src/acoustic_feature_extraction.py`
  - candidate acoustic feature extraction from sliced WAV files
  - diary and start-cue outputs are saved separately
- `src/main_analysis.py`
  - binary classification of officers with depressive symptoms (PHQ-9 >= 10) versus minimal symptoms (PHQ-9 <= 4)
  - five classifiers under repeated stratified 3-fold x 20 resampling, with cluster-bootstrap confidence intervals
  - demographic baseline (age and sex)
  - nested stability-selected reduced model
  - temporal analyses (cumulative days 1-15 and sliding windows)
- `src/supplementary_analyses.py`
  - permutation test (Supplementary Figure S1)
  - Brier score and reliability diagram (Supplementary Figure S2)
  - Cohen's d by modality and bootstrap confidence intervals for AUROC differences (Supplementary Figure S3)
  - SHAP summary for the combined-feature elastic net (Supplementary Figure S4)
  - three-class analysis (Supplementary Figure S5, Supplementary Table S1)
- `resources/lexical_category_schema.json`
  - category-level mapping for the nine lexical features of the main model
- `requirements.txt`
  - package versions used for the reported analyses

## What is not included

- raw audio recordings and participant-level data (not publicly shareable under the informed-consent terms)
- the full Korean lexicon used for rule-based word-to-subdomain assignment
- occupation-specific vocabulary lists and the misspelling normalization dictionary

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── example_commands.txt
├── resources/
│   └── lexical_category_schema.json
└── src/
    ├── acoustic_feature_extraction.py
    ├── main_analysis.py
    └── supplementary_analyses.py
```

## Input files

| Argument | Content | Required columns |
|---|---|---|
| `--diary-csv` | utterance-level acoustic features (output of `acoustic_feature_extraction.py`) | `prt`, `day`, acoustic feature columns |
| `--vocab-csv` | one row per spoken word with its lexical category | `prt`, `day`, `word`, `main_domain`, `sub_domain` |
| `--survey-csv` | one row per participant | `prt`, `phq9_1st`, `age`, `gender` |

## Model features

The combined model uses 35 participant-level features: 26 acoustic (the across-day mean and across-day standard deviation, prefixed `std_`, of 13 day-level acoustic variables) and 9 lexical:

`lex_pos_affect`, `lex_neg_dep`, `lex_neg_stress`, `lex_wellness`, `lex_daily_burden`, `lex_self_focus`, `domain_entropy`, `global_sub_entropy`, `lag1_word_jaccard_mean`

`acoustic_feature_extraction.py` extracts a broader set of candidate descriptors; the 13 retained variables are listed in Table 2 of the manuscript. The start cue (`start_recording`) is exported separately for quality control and was not used in the models.

## Installation

Python 3.11.7 was used.

```bash
pip install -r requirements.txt
```

## Usage

### 1. Extract candidate acoustic features

```bash
python src/acoustic_feature_extraction.py --target-folder /path/to/sound --save-diary-csv outputs/diary_features.csv --save-start-csv outputs/start_recording_features.csv
```

### 2. Main analyses

```bash
python src/main_analysis.py --diary-csv outputs/diary_features.csv --vocab-csv /path/to/embedded_words.csv --survey-csv /path/to/survey.csv --out-dir results/main
```

Add `--skip-temporal` to run the main evaluation without the temporal analyses.

### 3. Supplementary analyses

```bash
python src/supplementary_analyses.py --diary-csv outputs/diary_features.csv --vocab-csv /path/to/embedded_words.csv --survey-csv /path/to/survey.csv --out-dir results/supplementary
```

Options: `--skip-permutation`, `--skip-shap`, `--skip-three-class`, `--n-permutations 1000`, `--dpi 400`.

Figures are written as PNG and LZW-compressed TIFF at 400 dpi.

## Reproducibility notes

- The random seed is fixed (`SEED = 91`) for fold assignment, bootstrap resampling, and model initialization.
- Primary analyses aggregate features across all analyzable recording days per participant; temporal analyses use days 1-15.
- Elastic net, SVM, and random forest results are deterministic given the seed. The 1D-CNN depends on the PyTorch build and device, so its values can differ slightly across machines.
- The three-class analysis in `supplementary_analyses.py` follows the same classifiers and resampling scheme as the binary analysis. Values can differ from Supplementary Table S1 in the third decimal place.

## Citation

If you use this repository, please cite the associated manuscript.
