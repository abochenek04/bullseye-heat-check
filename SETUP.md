# Setup

These steps recreate every result in the project, from loading the shot data to the final Bulls test.

## 1. Requirements

- Python 3.9 or newer
- A way to run Jupyter notebooks, such as VS Code with the Jupyter extension, or JupyterLab
- (no GPU)

## 2. Get the code

```bash
git clone https://github.com/abochenek04/bullseye-heat-check.git
cd bullseye-heat-check
```

## 3. Install the libraries

From the project folder, install everything listed in `requirements.txt`
(pandas, numpy, scikit-learn, torch, matplotlib):

```bash
python3 -m pip install -r requirements.txt
```

If you run the notebooks outside VS Code, also install Jupyter:

```bash
python3 -m pip install jupyter
```

## 4. Data

The 2024–25 NBA shot data is already included in the repository at
`data/raw/NBA_2025_Shots.csv.zip`, so no download is needed. The notebooks read it directly from
the ZIP file. The original source is listed in ATTRIBUTION.md.

## 5. Run the notebooks in order

Open the `notebooks/` folder and run each notebook from top to bottom (Restart, then Run All):

| Notebook | What it does |
|---|---|
| `01_inspect_shots.ipynb` | Loads the data and builds the "last three makes" feature |
| `02_split_shots.ipynb` | Splits shots into training (Oct–Jan), validation (Feb), and Bulls test (Mar–Apr) |
| `03_model.ipynb` | Baselines, logistic regression, and tuning |
| `04_ablation.ipynb` | Tests the streak and prior-game form features |
| `05_neural_network.ipynb` | Trains and compares the neural network |
| `06_the_bulls.ipynb` | Final Bulls test, bootstrap, interpretation, error analysis, and saves models |

Each notebook loads the data on its own through the shared code in `src/`, so they can also be run
individually. Results are the same on every run because all random steps use fixed seeds.

## 6. Saved models

Notebook 06 saves the trained models to `models/`. Logistic regression models are `.joblib` files
and can be loaded with `joblib.load`. The neural networks are saved as weights (`.pt`): build a
`ShotNet` from `src/neural_net.py`, then load the weights with
`net.load_state_dict(torch.load(path))`.