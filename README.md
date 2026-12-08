# Brain-Connectome GNN for Sex Classification

Predicts participant sex (`Sex_F`) from resting-state fMRI connectomes and
demographic/questionnaire data (WiDS Datathon 2025), using a GNN on the
Schaefer-200 parcellation.

## Data

Not included. Expected layout, one level above this repo:

```
widsdatathon2025_new/
├── Schaefer200_merged_labels.csv
└── TRAIN_NEW/
    ├── TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv
    ├── TRAIN_CATEGORICAL_METADATA_new.xlsx
    ├── TRAIN_QUANTITATIVE_METADATA_new.xlsx
    └── TRAINING_SOLUTIONS.xlsx
```

## Pipeline

```mermaid
flowchart TD
    A["data_access.py<br/>align tables · impute (train-fit) · stratified split 776/194/243"]
    B["graph_data.py<br/>200×200 connectomes · node strength · weighted clustering"]
    C["atlas.py<br/>ROI coordinates · network / component labels"]
    D["logistic_regression.py<br/>baseline"]
    E["GNN_data.py<br/>build one PyG graph per participant"]
    F["GNN_train.py<br/>train · early stop on val AUC · evaluate on test"]
    T["transformer_3.py<br/>aggregate signed connectivity · train · select by val AUC · evaluate on test"]
    A --> B --> C
    C --> D
    C --> E --> F
    B --> T
    C --> T
```

```bash
pip install -r requirements.txt
python data_access.py
python graph_data.py
python atlas.py
python logistic_regression.py
python GNN_train.py
```

Outputs go to `dataStorage/`; each GNN run saves its metrics, history and curves to `dataStorage/GNN_Run/<run>/`.

## Model

```mermaid
flowchart TD
    subgraph gnn [GNN]
        G["Participant graph<br/>200 nodes · weighted edges (see below)"]
        X["Node features<br/>strength · clustering · atlas"]
        Q["Global features<br/>demographics · questionnaires · graph summary features"]
        C1["GCNConv → ReLU → Dropout"]
        C2["GCNConv → ReLU"]
        S["Concat input strength · clustering to each node"]
        R["Readout (one of)<br/>node: flatten 200 nodes<br/>network: mean pool within 17 networks → flatten<br/>component: mean pool within 54 components → flatten"]
        M["Linear → ReLU → Dropout"]
        H["Concat → Dropout → Linear"]
        G --> C1
        X --> C1
        C1 --> C2 --> S --> R --> H
        Q --> M --> H
    end

    subgraph transformer [Transformer]
        TC["Signed mean connectivity<br/>17 networks or 54 components"]
        TE["Project each connectivity row · add learned position embeddings"]
        TA["3 Transformer blocks → LayerNorm"]
        TR["Flatten → Dropout → Linear"]
        TQ["Quantitative metadata · graph summary features"]
        TM["Dropout → Linear"]
        TS["Add logits"]
        TC --> TE --> TA --> TR --> TS
        TQ --> TM --> TS
    end

    Y["P(female)"]
    H --> Y
    TS --> Y

    style gnn fill:#60a5fa,fill-opacity:0.14,stroke:#60a5fa
    style transformer fill:#34d399,fill-opacity:0.14,stroke:#34d399
```

**GNN graph construction** (one graph per participant):

- **Nodes:** the 200 Schaefer ROIs.
- **Edge weight:** |r<sub>ij</sub>|, the absolute value of the precomputed Pearson correlation between ROIs *i* and *j*, taken from the provided connectome file (`..._36P_Pearson.csv`).
- **Sparsification:** keep an edge only if |r<sub>ij</sub>| is in that participant's top 20% of the 19,900 ROI pairs. The graph is undirected, with no self-loops.
- **Node features:** strength (Σ<sub>j</sub>|r<sub>ij</sub>|) and weighted clustering coefficient, both computed on the dense |r| matrix, then z-scored per ROI using the mean and SD across training participants; plus fixed atlas features (RAS coordinates, one-hot network and component).

GNN loss: BCEWithLogits. Optimiser: AdamW, with a separate weight decay on the global branch.
The decision threshold is chosen on validation and applied unchanged to test.

## Results

Single split (train/val/test = 776/194/243), single training seed.
Hyperparameters were selected on the validation set only (for the GNN, separately for each readout); test metrics are reported for the selected configuration.

| Model | Val AUC | Test AUC | Test Acc |
|---|---|---|---|
| Logistic regression (C = 0.01) | 0.645 | 0.744 | 0.749 |
| GNN, node readout | 0.665 | 0.757 | 0.724 |
| GNN, network readout | 0.675 | 0.719 | 0.560 |
| GNN, component readout | 0.665 | 0.726 | 0.543 |

Test AUC exceeds validation AUC for every model, including the linear baseline,
which points to split variance rather than overfitting to the test set
(with ~200 samples, the standard error of AUC is ≈ 0.04).
Differences between models are within this range. Cross-validated mean ± std is in progress.

## Transformer follow-up

The Transformer uses signed mean connectivity between 17 networks or 54 components,
plus quantitative metadata and graph summary features. Within-group means exclude
ROI self-connections.

```bash
python transformer_3.py --group both --steps 1000
```

Same split, seed 42. Checkpoints were selected by validation AUC.

| Input | Val AUC | Test AUC |
|---|---|---|
| 17 networks | 0.619 | 0.661 |
| 54 components | 0.709 | 0.766 |

Metrics are saved to `dataStorage/Transformer_3_Run/<run>/`.

## Tests

```bash
python test_graph_data.py
python test_gnn_data.py
python test_logistic_results.py gender
python test_transformer_3.py
```

## Environment

Python 3.13 · PyTorch 2.10 · PyG 2.8 · scikit-learn 1.5 · NetworkX 3.6 · pandas 3.0
