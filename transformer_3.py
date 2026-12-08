"""Run network and component mean-connectivity Transformers sequentially.

python3 transformer_3.py
python3 transformer_3.py --group network --steps 1000
Uses signed ROI means; excludes ROI self-connections, retains within-group means.
A singleton group's diagonal is zero (there are no eligible ROI pairs).
"""
import argparse
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, f1_score
from copy import deepcopy

# Same architecture and training settings as transformer.py.
group = 'component'
batch_size = 64
eval_iter = 20
edge_embd = 32
head_embd = 16
dropout = 0.4
n_layers = 3
learning_rate = 3e-4
iter_times = 1000
iter_interval = 20
weight_decay = 0.3


def aggregate_connectivity(graphs, group_id):
    graphs = np.asarray(graphs)
    group_id = np.asarray(group_id)
    if graphs.ndim != 3 or graphs.shape[1:] != (len(group_id), len(group_id)):
        raise ValueError('Expected participant x ROI x ROI matrices matching group_id')
    if not np.isfinite(graphs).all() or not np.allclose(graphs, graphs.transpose(0, 2, 1)):
        raise ValueError('Connectivity matrices must be finite and symmetric')
    labels, inverse = np.unique(group_id, return_inverse=True)
    membership = np.eye(len(labels))[inverse]
    counts = membership.sum(axis=0)
    pair_counts = counts[:, None] * counts[None, :]
    pair_counts[np.diag_indices(len(labels))] -= counts
    # Subtract self-connections even if the source diagonal is nonzero.
    sums = (membership.T @ graphs) @ membership
    self_sums = np.diagonal(graphs, axis1=1, axis2=2) @ membership
    diagonal = np.arange(len(labels))
    sums[:, diagonal, diagonal] -= self_sums
    means = np.divide(sums, pair_counts, out=np.zeros_like(sums), where=pair_counts > 0)
    return means.astype(np.float32)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(edge_embd,head_embd,bias=False)
        self.key = nn.Linear(edge_embd,head_embd,bias=False)
        self.value = nn.Linear(edge_embd,head_embd,bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        Q = self.query(x) #B,n_nodes,head_embd
        K = self.key(x)
        V = self.value(x)
        wei = Q @ K.transpose(-2,-1) * head_embd ** (-0.5) #B,n_nodes,200
        wei = F.softmax(wei,dim=-1)
        wei = self.dropout(wei)
        out = wei @ V #B,n_nodes,head_embd

        return out

class MultiHeads(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.multiheads = nn.ModuleList([Head() for _ in range(head_size)])
        self.proj = nn.Linear(edge_embd,edge_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        x = torch.cat([h(x) for h in self.multiheads],dim=-1)
        x = self.proj(x)
        out = self.dropout(x)

        return out

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(edge_embd,4*edge_embd),
            nn.ReLU(),
            nn.Linear(4 * edge_embd,edge_embd),
            nn.Dropout(dropout)
        )

    def forward(self,x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.multiheads = MultiHeads(edge_embd//head_embd)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(edge_embd)
        self.ln2 = nn.LayerNorm(edge_embd)

    def forward(self,x):
        x = x + self.multiheads(self.ln1(x))
        out = x + self.ffwd(self.ln2(x))

        return out

class Globalnet(nn.Module):
    def __init__(self,f_dim):
        super().__init__()
        self.g_net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(f_dim,1),
            #nn.ReLU(),
            #nn.Linear(int(0.5*f_dim),1),

        )

    def forward(self,x):
        return self.g_net(x) #B,1


class Pipeline(nn.Module):
    def __init__(self,n_nodes,f_dim):
        super().__init__()
        self.tok_emb_table = nn.Linear(n_nodes,edge_embd)
        self.pos_emb_table = nn.Embedding(n_nodes,edge_embd)

        self.blocks = nn.Sequential(*[Block() for _ in range(n_layers)])
        self.ln = nn.LayerNorm(edge_embd)
        self.pred = nn.Linear(n_nodes * edge_embd,1)
        self.pool = nn.Linear(edge_embd,1)
        self.l_global = Globalnet(f_dim)
        self.final = nn.Linear(2,1)
        self.dropout = nn.Dropout(dropout)
        self.criteria = nn.BCEWithLogitsLoss()


    def forward(self,x,x_g=None,y=None):
        tok_emb = self.tok_emb_table(x)
        pos_emb = self.pos_emb_table(torch.arange(x.shape[1], device=x.device))

        x = tok_emb + pos_emb # B,n_nodes,edge_embd
        x = self.blocks(x)
        x = self.ln(x) #B,n_nodes,edge_embd
        x = x.flatten(start_dim=1) # B,n_nodes*edge_embd
        x = self.dropout(x)
        x = self.pred(x) # B,1

        if x_g is not None:
            x = x + self.l_global(x_g)


        logit = x.squeeze(1)

        if y is None:
            loss = None
        else:
            loss = self.criteria(logit,y)

        return logit,loss

def train_group(group, G, global_x, target, split_indices, seed, steps, run_dir):
    # Reset both experiments to the same seed and use the same split.
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = split_indices['train_idx'], split_indices['val_idx']
    Y = np.asarray(target)
    history = []
    best_val_auc = float('-inf')
    best_step=None
    best_state=None

    print(f'\n{group}: input {G.shape}', flush=True)
    train_x = torch.tensor(G[tr], dtype=torch.float32)
    train_y = torch.tensor(Y[tr], dtype=torch.float32)
    train_g_x = torch.tensor(global_x[tr],dtype=torch.float32)

    val_x = torch.tensor(G[va], dtype=torch.float32)
    val_g_x = torch.tensor(global_x[va],dtype=torch.float32)

    mu,sd = train_x.mean(0),train_x.std(0)+1e-6
    train_x,val_x = (train_x - mu)/sd, (val_x - mu)/sd
    val_y = torch.tensor(Y[va], dtype=torch.float32)

    F_num = (val_y == 1).sum()
    M_num = (val_y == 0).sum()

    def get_batches(purpose):
        data_x, data_g_x, data_y = (train_x, train_g_x,train_y) if purpose == "train" else (val_x, val_g_x, val_y)
        if purpose == 'train':
            idx = torch.randint(len(data_x), (batch_size,))
            data_x,data_g_x,data_y = data_x[idx], data_g_x[idx],data_y[idx]
        return data_x,data_g_x,data_y

    @torch.no_grad()
    def estimate(i):
        nonlocal  best_val_auc, best_step, best_state

        model.eval()
        for split in ['train','val']:
            if split == 'train':
                losses = torch.zeros(eval_iter)
                for k in range(eval_iter):
                    xb,x_gb,yb = get_batches(split)
                    logit,loss = model(xb,x_gb,yb)
                    loss = loss.item()
                    losses[k] = loss
                train_loss = losses.mean()
            else:
                xb,x_gb,yb = get_batches(split)
                logit,loss = model(xb,x_gb,yb)
                val_loss = loss.item()
                auc = roc_auc_score(yb,logit)
                prob = F.sigmoid(logit)
                prob_int = (prob>=0.5).long()
                acc = (yb == prob_int).float().mean()
                f1 = f1_score(yb,prob_int,average='macro')
                F_num = (prob_int == 1).sum()
                M_num = (prob_int == 0).sum()
                if auc > best_val_auc:
                    best_val_auc = float(auc)
                    best_step = i
                    best_state = deepcopy(model.state_dict())
        print(f"step {i}: train loss: {train_loss:.4f} val loss: {val_loss:.4f} AUC: {auc:.2f} ACC:{acc:.2f} f1: {f1:.2f} Female_num:{F_num} Male_num: {M_num}")


        history.append({"step": i, "train_loss": float(train_loss), "val_loss": val_loss,
                        "val_auc": auc, "val_accuracy": float(acc), "val_f1": f1})
        model.train()
        return


    model = Pipeline(G.shape[1], global_x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)

    print(f"Val set distribution: Female number: {F_num}, Male Number: {M_num}")
    for i in range(steps):
        if i % iter_interval == 0 or i == steps-1:
            estimate(i)

        xb,x_gb,yb = get_batches('train')

        logit,loss = model(xb,x_gb,yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # Report the final update as well (the original loop evaluates before updates).
    estimate(steps)
    pd.DataFrame(history).to_csv(run_dir / f'{group}_history.csv', index=False)

    model.load_state_dict(best_state)
    model.eval()

    test_idx = split_indices['test_idx']
    test_x = torch.tensor(G[test_idx],dtype=torch.float32)
    test_x = (test_x - mu)/sd
    test_global_x = torch.tensor(global_x[test_idx],dtype=torch.float32)

    with torch.no_grad():
        test_logits,_=model(test_x,test_global_x)

    test_auc = roc_auc_score(Y[test_idx],test_logits.numpy())
    print(f"{group}:best step={best_step},"
          f'best validation auc={best_val_auc:.4f}, test auc = {test_auc:.4f}')

    pd.DataFrame([{
        'group':group,
        'seed':seed,
        'best_step':best_step,
        'best_val_auc':best_val_auc,
        'test_auc':test_auc,
    }]).to_csv(run_dir/f'{group}_metrics.csv',index=False)

    torch.save({
        'model': model.state_dict(), 'group': group,
        'mu': mu, 'sd': sd, 'seed': seed, 'best_step':best_step, 'best_val_auc':best_val_auc,
    }, run_dir / f'{group}_model.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['both', 'network', 'component'], default='both')
    parser.add_argument('--steps', type=int, default=iter_times)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')

    from config import split_indices, data_store, y_results, seed, fMRI_Connectome
    from input_data import ensure_inputs, build_global_inputs
    ensure_inputs()
    global_x, _ = build_global_inputs()
    with (data_store / 'graph_lists.pkl').open('rb') as f:
        graphs = pickle.load(f)
    with (data_store / 'atlas_node_features.pkl').open('rb') as f:
        atlas = pickle.load(f)
    target = y_results['y_gender']
    assert len(graphs) == len(global_x) == len(target), 'Participant counts differ'
    assert np.array_equal(atlas['roi_labels'], np.arange(1, 201)), 'Unexpected ROI order'
    assert target.isin([0, 1]).all(), 'Invalid gender labels'
    run_dir = data_store / 'Transformer_3_Run' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True)
    print(f'Results: {run_dir}', flush=True)
    groups = ['network', 'component'] if args.group == 'both' else [args.group]
    for group in groups:
        id_key, name_key = ('network_id', 'network_name') if group == 'network' else ('compo_id', 'compo_name')
        G = aggregate_connectivity(graphs, atlas[id_key])
        with (run_dir / f'{group}_matrices.pkl').open('wb') as f:
            pickle.dump({'matrices': G, 'group_names': atlas[name_key],
                            'participant_id': fMRI_Connectome['participant_id'].to_numpy()}, f)
        train_group(group, G, global_x, target, split_indices, seed, args.steps, run_dir)


if __name__ == '__main__':
    main()
