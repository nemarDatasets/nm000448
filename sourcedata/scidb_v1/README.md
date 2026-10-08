# TSH sEEG Dataset

We introduce a large stereo-electroencephalography (sEEG) dataset of 19 participants with 2,882 electrode contacts while listening to an 80-minute Mandarin Chinese audiobook, *The Straw House*. Alongside the recordings, we provide features of the speech materials, spanning acoustic metrics, segmentation boundaries, and lexical properties. We validate the recordings with event-related responses and multivariate temporal response function analyses, and provide detailed tutorials for raw-data preprocessing and the validation analyses. This large-scale dataset serves as a benchmark for studying natural Mandarin Chinese speech comprehension.

## Data Download

Large raw recordings, anatomical images, audio files, stimulus derivatives, and neural derivatives are distributed through the data release: `[TBD]`


## Dataset Contents

The complete release is organized in an iEEG-BIDS compatible structure:

- `sub-XX/`: subject-level BIDS folders with raw sEEG recordings and anatomical images.
- `coords/`: electrode contact coordinates and anatomical labels in native/world coordinate spaces.
- `stimuli/`: the derivatives of the speech materials. 
- `derivatives/`: preprocessed broadband and high-gamma neural signals, ERP/TRF validation outputs, and generated figures.
- `Tutorial/`: notebooks for preprocessing, stimulus generation, ERP analysis, and TRF fitting.
- `code/`: codes for preprocessing, stimulus generation, and validation analyses.


## Stimulus Features 

We provide features of the speech materials in three categories: (1) acoustic metrics, including the broadband envelope, envelope peaks, rate peaks, and mel spectrogram; (2) segmentation boundaries, including the onsets and offsets of phonemes, characters, and sentences; and (3) lexical properties, including character frequency, along with surprisal, entropy, and contextual character embeddings from GPT-2.

Additionally, syntactic annotations were generated with HanLP, including phrase boundaries, part-of-speech tags, dependency parse tree, and constituency parse tree.

## Neural Derivatives

Preprocessed broadband and high-gamma neural signals are under `derivatives/sEEGprep/`. Code for extracting other frequency bands is provided at `code/preprocess/4_preprocess.py`

## Environment

The `TSH-base` environment supports tutorials, preprocessing, stimulus-feature generation, ERP/TRF analyses, and most validation scripts. The `TSH-mlab-vis` environment supports Mayavi-based 3D brain-surface rendering.

Construct a virtual environment for this project.

```bash
conda env create -f base_environment.yml
conda env create -f mlab_vis_environment.yml
# Notice: Mayavi-based rendering in the `TSH-mlab-vis` environment requires a graphical display and may not work on a headless server or over a plain SSH session.
```

## Reproducing the figures

To reproduce figures in the paper, run the following commands.

Figure 1：

```bash
conda run -n TSH-base python "code/technical validation/Fig1_coords_butterfly.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig1_coords_labels.py"
```

Figure 3：

```bash
conda run -n TSH-base python "code/technical validation/Fig3_plot_single_sentence_highgamma.py"
conda run -n TSH-base python "code/technical validation/Fig3_ERP.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig3_ERP_peak_coords.py"
```

Figure 5：

```bash
conda run -n TSH-base python "code/technical validation/Fig5_TRF.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig5_TRF_peak_coords.py"
```

## Citation

Please cite the TSH dataset manuscript when available:

- Manuscript citation: `[TBD]`
