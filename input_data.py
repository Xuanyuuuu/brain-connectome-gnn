"""Shared Transformer/GNN inputs without constructing PyG graphs."""
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def ensure_inputs():
    from config import data_store
    graph_files = [
        'graph_lists.pkl', 'nodes_strengths', 'nodes_clusterings',
        'graphs_modularities', 'region_connectivity_features.csv',
        'interhemispheric_features.csv',
    ]
    if not all((data_store / name).exists() for name in graph_files):
        from graph_data import main
        print('Preparing new-data graph features (first run may take a while)...', flush=True)
        main()
    if not (data_store / 'atlas_node_features.pkl').exists():
        from atlas import main
        main()


def build_global_inputs(include_categorical=False):
    from config import (
        data_store, demography_data_imputed, split_indices,
        load_graph_features, categorical_values,
    )
    graph_level = load_graph_features()
    participant_id = graph_level['node_strengths']['participant_id']
    train_idx = split_indices['train_idx']
    demo = demography_data_imputed.reset_index(drop=True)
    assert np.array_equal(demo["participant_id"].to_numpy(), participant_id), "Demography order differs"

    region = graph_level["region_features"]
    assert np.array_equal(region.index.to_numpy(), participant_id), "Region order differs"
    region=region.reset_index(drop=True)
    modularity = graph_level["graphs_modularities"]["graphs_modularities"]
    assert np.array_equal(graph_level["graphs_modularities"]["participant_id"], participant_id)

    interhemispheric_cols = ["mean_interhemispheric_fc", "hemisphere_connection_ratio"]
    interhemispheric_features = graph_level["interhemispheric_features"].loc[:,interhemispheric_cols]
    assert np.array_equal(interhemispheric_features.index.to_numpy(), participant_id), "Interhemispheric order differs"


    start_col = demo.columns.get_loc("Basic_Demos_Study_Site")
    categorical_cols = [c for c in demo.columns[start_col:] if c != "age_missing"]

    demo = pd.concat([
        demo, region, interhemispheric_features.reset_index(drop=True),
        pd.DataFrame({'modularity': modularity}),
    ], axis=1)
    numeric_cols = [c for c in demo.columns[:start_col] if c != "participant_id"]
    numeric_cols += region.columns.tolist() + ['modularity'] + interhemispheric_cols

    transformers = [
        ("numeric", StandardScaler(), numeric_cols),
    ]
    if include_categorical:
        transformers.append(("categorical", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ), categorical_cols))
    transformers.append(
        ("binary", "passthrough", ["age_missing"]),
    )
    global_preprocess = ColumnTransformer(transformers)

    global_preprocess.fit(demo.iloc[train_idx])
    global_x = global_preprocess.transform(demo).astype(np.float32)
    assert np.isfinite(global_x).all(), "Non-finite global features"
    print(f"Global input: {global_x.shape}")

    with (data_store / 'global.pkl').open('wb') as f:
        pickle.dump(global_x, f)
    with (data_store / 'global_preprocess.pkl').open('wb') as f:
        pickle.dump({
            'preprocess': global_preprocess,
            'participant_id': participant_id,
            'train_idx': train_idx,
        }, f)
    return global_x, global_preprocess
