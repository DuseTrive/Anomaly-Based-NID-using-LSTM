<p align="center">
  <img src="docs/assets/header.gif" alt="LSTM Network IDS: anomaly-based DDoS detection on CSE-CIC-IDS2018 with Keras" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-3-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow / Keras 3">
  <img src="https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter notebook">
  <img src="https://img.shields.io/badge/status-learning%20project-lightgrey" alt="Status: learning project">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence">
</p>

# Anomaly-Based Network Intrusion Detection with LSTM

A single Jupyter notebook (`LSTM.ipynb`) that trains a Long Short-Term Memory (LSTM) network to tell **benign** traffic from **DDoS (LOIC-HTTP)** traffic, using one day of the public **CSE-CIC-IDS2018** dataset (20 February 2018).

It is a learning project: the notebook walks through loading, cleaning, sequencing and training, with charts along the way.

<p align="center">
  <img src="docs/assets/usage.gif" alt="Terminal: pip install -r requirements.txt, then jupyter notebook LSTM.ipynb" width="80%">
</p>

## What the notebook does

| Step | What happens |
| --- | --- |
| Load | Reads `data_4.csv` (the dataset's `02-20-2018.csv`, renamed) with pandas. |
| Clean | Replaces spaces in column names with `_`, turns infinite values into NaN and drops any column that contains NaN, then drops the `Timestamp`, `Flow_ID`, `Src_IP` and `Dst_IP` columns. |
| Label | Maps `Benign` to `0` and `DDoS attacks-LOIC-HTTP` to `1` (the only two labels in that day's file). |
| Balance | Randomly samples benign rows down to the number of DDoS rows (576,191 each), then shuffles. |
| Subset | Keeps the first 15,000 shuffled rows (`num_data`, adjustable) and splits them 70 / 15 / 15 into train, validation and test. |
| Sequence | Cuts each split into windows of 10 rows, starting a new window every 5 rows. Each window gets the label of its last row. `Label` is not used as an input feature. |
| Normalise | Scales all three splits with the training set's mean and standard deviation. |
| Train | Two stacked LSTM layers (64 and 32 units), dropout 0.2, ReLU, and a 2-unit softmax output. Adam optimiser, categorical cross-entropy, batch size 16, up to 100 epochs with early stopping on validation loss (patience 10). |
| Chart | Plots training and validation loss and accuracy per epoch. |

## Results

> [!IMPORTANT]
> The charts and saved outputs in the notebook come from the **original run**, before the December 2026 fixes. In that run the labels were not lined up with the sequences, the label column was fed in as a feature, and validation data was not scaled the same way as training data. Training stopped early after 22 epochs at about 58% training accuracy and 48% validation accuracy, which is no better than chance for two balanced classes. Re-run the notebook to get results for the fixed code.

<table>
  <tr>
    <td align="center"><img src="IMG/Data%20chart.png" width="100%"><br><em>Flow duration vs forward packets, benign (blue) and DDoS (red)</em></td>
    <td align="center"><img src="IMG/loss.png" width="100%"><br><em>Loss per epoch (original run)</em></td>
    <td align="center"><img src="IMG/accuracy.png" width="100%"><br><em>Accuracy per epoch (original run)</em></td>
  </tr>
</table>

In the original loss and accuracy charts the axis labels are swapped (epochs are on the x axis). The notebook now labels them correctly.

## Requirements

- Python **3.12 or newer** (needed by numpy 2.5 and scikit-learn 1.10)
- The libraries in [`requirements.txt`](requirements.txt): pandas, numpy, scikit-learn, TensorFlow, Keras 3, matplotlib and Jupyter Notebook
- The dataset file `02-20-2018.csv` from CSE-CIC-IDS2018. It is not in this repo.
- Enough memory to load the whole CSV with pandas (about 7.9 million rows and 84 columns)

## Setup and usage

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the libraries
pip install -r requirements.txt

# 3. Download 02-20-2018.csv and save it next to the notebook as data_4.csv
#    Kaggle mirror: https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv
#    Original source: https://www.unb.ca/cic/datasets/ids-2018.html

# 4. Open the notebook and run all cells
jupyter notebook LSTM.ipynb
```

### Settings you can change in the notebook

| Variable | Default | Meaning |
| --- | --- | --- |
| `num_data` | `15000` | How many balanced rows to use for training, validation and testing (up to 1,152,382). |
| `seq_length` | `10` | Rows per LSTM input sequence. |
| `seq_overlap` | `5` | Rows between the start of one sequence and the next. |
| `epochs`, `batch_size` | `100`, `16` | Passed to `model.fit`. Early stopping usually ends training sooner. |

## Project layout

```text
.
├── LSTM.ipynb          # the whole project: cleaning, sequencing, model, charts
├── requirements.txt    # library versions for the notebook
├── IMG/                # charts exported from the original run
├── docs/assets/        # README GIFs
├── CLAUDE.md           # rules for AI agents working on this repo
└── LICENSE             # MIT
```

## Known limits

- The test split is prepared, but the notebook does not evaluate the model on it yet.
- Normalisation uses one mean and standard deviation across all features, not one per feature.
- Some notebook text (the "Date Analysis" and "Creating Training and Testing arrays" notes) was copied from the SVM version of this project and still mentions SVM.

## Security and data notes

- The dataset is public research data. IP addresses in the saved outputs belong to that dataset's lab network.
- No credentials, keys or personal data are needed or stored. `data_4.csv` and other CSV files are git-ignored.

## Related

- Same dataset with a Support Vector Machine: [Anomaly-Based-NID-using-svm](https://github.com/DuseTrive/Anomaly-Based-NID-using-svm)

## License

MIT. See [LICENSE](LICENSE).
