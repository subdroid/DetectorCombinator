# DetectorCombinator
 
**Research code from my PhD at ÚFAL, Charles University, on how multilingual language models handle different languages internally. Some neurons appear to *detect* which language the input is in, and others *combine* information across languages. This repo holds the experiments that locate these neurons in XGLM and the follow-up fine-tuning experiments on them.**
 
📄 Paper: _add link_
 
## What's here
 
The repo has been archived down to the final experiment. The neuron-extraction code from earlier commits is still in the git history.
 
| File | Purpose |
|---|---|
| `model_ft.py` | Fine-tunes XGLM (564M, 2.9B) with a **layer-targeted auxiliary loss**: hidden states at a chosen layer are clustered with K-means (k=2), and a term that pushes the two cluster centroids apart is added to the LM loss. Layers are swept in `ascending`, `descending` or `random` order. A layer-wise fine-tuning (LIFT) variant, which freezes all but the target layer, is included. |
| `model_load.py` | Loads the saved fine-tuned checkpoints for evaluation |
| `run_ft.sh`, `slurm_ft.sh` | SLURM submission on the ÚFAL GPU cluster (1×40 GB GPU) |
 
Earlier stages (see `git log`):
- Extract multilingual neurons with a language-modelling objective
- Sort activations for detector and combinator neurons across 4 language pairs
- Neuron clustering, plotting and translation evaluation
 
## Run
 
```bash
pip install torch transformers scikit-learn pandas matplotlib tqdm
export DATA_DIR=/path/to/parallel/data     # TODO: replace the hard-coded path in model_ft.py with this
python model_ft.py                         # or: bash run_ft.sh on a SLURM cluster
```
 
## Status
Archived research code (2024), kept for reproducibility of the paper. It isn't maintained.
 
