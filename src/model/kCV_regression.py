import numpy as np
import pandas as pd
import networkx as nx
import os 
import joblib
import json
import random

from typing import Any, Dict, List, Tuple, Set
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score
)
os.environ["PYTHONHASHSEED"] = "42"
random.seed(42)
np.random.seed(42)

from src.m_utilis.p_disjoint_split import protein_disjoint_split

def pick_thr_by_f1(
    y_true:np.ndarray,
    y_score: np.ndarray,
    n_grid: int=200
) -> Tuple[float, float]:
    
    # pick threshold that maximizes f1
    
    thresholds = np.linspace(0.0, 1.0, n_grid)
    best_thr = 0.5
    best_f1 = -1.0
    
    for thr in thresholds:
        y_pred = (y_score >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr 
    return float(round(best_thr, 2)), float(round(best_f1, 2))

def eval_binary(
    y_true: np.ndarray, 
    y_score: np.ndarray,
    threshold: float = 0.5,
    prefix: str = ""
) -> Dict[str, float]:
    
    from sklearn.metrics import(
        accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    )
    
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    
    out = {
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0),
        f"{prefix}ap": average_precision_score(y_true, y_score),
        f"{prefix}roc_auc": roc_auc_score(y_true, y_score),
        f"{prefix}tn": int(tn),
        f"{prefix}fp": int(fp),
        f"{prefix}fn": int(fn),
        f"{prefix}tp": int(tp),
    }
    
    return out 
    

def _make_protein_disjoint_folds(
    df: pd.DataFrame,
    q_col: str = "q",
    t_col: str = "t",
    class_col: str = "class",
    positive_label: int = 1,
    n_splits: int = 10,
    random_state: int = 42
) -> Tuple[List[Set[Any]], Dict[int, int]]:
    '''  
    Build protein-disjoint folds by:
    - making graph from positive pairs only 
    -finding connected components 
    -assigning whole components to folds greedily 
    '''
    work_df = df.copy().reset_index(drop=True)
    all_proteins = set(work_df[q_col]).union(set(work_df[t_col]))

    pos_df = work_df[work_df[class_col] == positive_label].copy()

    G = nx.Graph()
    G.add_nodes_from(all_proteins)
    G.add_edges_from(pos_df[[q_col, t_col]].itertuples(index=False, name=None))

    components = list(nx.connected_components(G))
    
    components = [sorted(list(c)) for c in nx.connected_components(G)]
    components = sorted(components, key=lambda x: (-len(x), x[0]))
    
    # # shuffle first, then short by descending size 
    # rng = np.random.default_rng(random_state)
    # rng.shuffle(components)
    # components = sorted(components, key=len, reverse=True)
    
    folds: List[Set[Any]] = [set() for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    
    for comp in components:
        smallest_fold_idx = int(np.argmin(fold_sizes))
        folds[smallest_fold_idx].update(comp)
        fold_sizes[smallest_fold_idx] += len(comp)
        
    protein_to_fold = {}
    for fold_idx, prots in enumerate(folds):
        for p in prots:
            protein_to_fold[p] = fold_idx
    
    return folds, protein_to_fold

def protein_disjoint_kfold_thr_cv(
    df:pd.DataFrame,
    feature_cols: List[str],
    label_col: str = "class",
    q_col: str = "q",
    t_col: str = "t",
    positive_label = 1,
    n_splits = 10,
    random_state = 42,
    max_iter: int = 5000,
    class_weight:str = "balanced",
    solver: str = "lbfgs",
    verbose: bool = True,
) -> Dict[str, Any]:
    '''  
    - builds folds using positive connected components 
    - trains on k-1 folds, validates on held-out fold
    - pools all out-of-fold predictions 
    - chooses a global threshold by maximizing F1 on pooled OOF predictions 
    '''
    required_cols = set(feature_cols + [label_col, q_col, t_col])
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work_df = df.copy().reset_index(drop=True)
    
    folds, protein_to_fold = _make_protein_disjoint_folds(
        work_df,
        q_col = q_col,
        t_col = t_col,
        class_col = label_col,
        positive_label = positive_label,
        n_splits=n_splits,
        random_state=random_state
    )
    
    fold_summaries = []
    oof_true = []
    oof_score = []
    oof_indices = []
    
    fold_pairs = [(i, i+1) for i in range(0, n_splits, 2)]
    
    for round_idx, (fold_a, fold_b) in enumerate(fold_pairs):
        val_proteins = set(folds[fold_a]).union(set(folds[fold_b]))
        train_proteins = set().union(*[folds[i] for i in range(n_splits) if i not in {fold_a, fold_b}])
        
        val_mask = work_df[q_col].isin(val_proteins) & work_df[t_col].isin(val_proteins)
        train_mask = work_df[q_col].isin(train_proteins) & work_df[t_col].isin(train_proteins)
        
        train_df = work_df[train_mask].copy()
        val_df = work_df[val_mask].copy()
        
        # leakage check 
        train_prots = set(train_df[q_col]).union(set(train_df[t_col]))
        val_prots = set(val_df[q_col]).union(set(val_df[t_col]))
        overlap = train_prots.intersection(val_prots)
        if overlap:
            raise ValueError(f"Protein leakage in fold {round_idx}: {list(overlap)[:10]}")

        if len(train_df) == 0 or len(val_df) == 0:
            if verbose:
                print(f"Skipping fold {round_idx}: empty train or validation set.")
            continue
        
        X_train = train_df[feature_cols].astype(float).values
        y_train = train_df[label_col].astype(int).values

        X_val = val_df[feature_cols].astype(float).values
        y_val = val_df[label_col].astype(int).values
        
        # skip unusable folds with only one class in train or val
        if len(np.unique(y_train)) < 2:
            if verbose:
                print(f"Skipping fold {round_idx}: training set has only one class.")
            continue

        if len(np.unique(y_val)) < 2:
            if verbose:
                print(f"Skipping fold {round_idx}: validation set has only one class.")
            continue
        
        model = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("logreg", LogisticRegression(
                max_iter=max_iter,
                class_weight=class_weight,
                solver="lbfgs",
                random_state=random_state
            ))
        ])
        
        model.fit(X_train, y_train)
        val_score = model.predict_proba(X_val)[:, 1]
        
        fold_thr, fold_best_f1 = pick_thr_by_f1(y_val, val_score, n_grid=200)
        fold_metrics = eval_binary(y_val, val_score, threshold = fold_thr, prefix=f"fold{round_idx}_")
        
        fold_summary = {
            "round": round_idx,
            "n_train_rows": len(train_df),
            "n_val_rows": len(val_df),
            "n_train_pos": int((y_train == 1).sum()),
            "n_val_pos": int((y_val == 1).sum()),
            "best_thr": fold_thr,
            "best_f1": fold_best_f1,
            **fold_metrics
        }
        
        fold_summaries.append(fold_summary)
        
        oof_true.append(y_val)
        oof_score.append(val_score)
        oof_indices.append(val_df.index.values)
        if verbose:
            print(f"\nRound {round_idx}")
            print(f"  train rows: {len(train_df)} | val rows: {len(val_df)}")
            print(f"  train pos : {(y_train == 1).sum()} | val pos : {(y_val == 1).sum()}")
            print(f"  best thr  : {fold_thr:.2f}")
            print(f"  best F1   : {fold_best_f1:.2f}")
        
    if len(oof_true) == 0:
        raise RuntimeError("No valid folds were produced.")
    
    oof_true = np.concatenate(oof_true)
    oof_score = np.concatenate(oof_score)
    oof_indices = np.concatenate(oof_indices)
    
    global_best_thr, global_best_f1 = pick_thr_by_f1(oof_true, oof_score, n_grid=500)
    pooled_metrics = eval_binary(oof_true, oof_score, threshold=global_best_thr, prefix="cv_")
    
    results = {
        "optimized_threshold": global_best_thr,
        "optimized_threshold_f1": global_best_f1,
        "fold_summaries": fold_summaries,
        "pooled_cv_metrics": pooled_metrics,
        "oof_true": oof_true,
        "oof_score": oof_score,
        "oof_indices": oof_indices,
        "protein_folds": folds,
    }
    
    if verbose:
        print("\nPooled out-of-fold threshold optimization")
        print(f"  optimized threshold: {global_best_thr:.2f}")
        print(f"  pooled CV F1       : {global_best_f1:.2f}")
        print(f"  pooled CV AP       : {pooled_metrics['cv_ap']:.2f}")
        print(f"  pooled CV ROC AUC  : {pooled_metrics['cv_roc_auc']:.2f}")

    return results

def fit_final_model_and_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    threshold: float,
    label_col: str = "class",
    random_state: int= 42,
):
    X_train = train_df[feature_cols].astype(float).values
    y_train = train_df[label_col].astype(int).values
    
    X_test = test_df[feature_cols].astype(float).values
    y_test = test_df[label_col].astype(int).values

    model = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("logreg", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state
        ))
    ])
    
    model.fit(X_train, y_train)
    test_score = model.predict_proba(X_test)[:, 1]

    metrics = eval_binary(y_test, test_score, threshold=threshold, prefix="test_")
    return model, metrics, test_score

def plot_pr_curve_cv_test(
    cv_y_true,
    cv_y_score,
    test_y_true,
    test_y_score,
    savepath: str = None,
):
    
    cv_y_true = np.asarray(cv_y_true)
    cv_y_score = np.asarray(cv_y_score)
    test_y_true = np.asarray(test_y_true)
    test_y_score = np.asarray(test_y_score)

    # PR curves
    cv_precision, cv_recall, _ = precision_recall_curve(cv_y_true, cv_y_score)
    test_precision, test_recall, _ = precision_recall_curve(test_y_true, test_y_score)

    # Average precision
    cv_ap = average_precision_score(cv_y_true, cv_y_score)
    test_ap = average_precision_score(test_y_true, test_y_score)

    # Base rates
    cv_base = float(np.mean(cv_y_true))
    test_base = float(np.mean(test_y_true))

    plt.figure(figsize=(8, 6))
    plt.plot(cv_recall, cv_precision, label=f"CV pooled (AP = {cv_ap:.3f})")
    plt.plot(test_recall, test_precision, label=f"Test (AP = {test_ap:.3f})")

    # Optional reference lines for positive prevalence
    plt.axhline(cv_base, linestyle="--", alpha=0.7, label=f"CV base rate = {cv_base:.3f}")
    plt.axhline(test_base, linestyle=":", alpha=0.7, label=f"Test base rate = {test_base:.3f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    # plt.title(title)
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()

    if savepath is not None:
        outdir = os.path.dirname(savepath)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
        plt.savefig(savepath, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

    metrics = {
        "cv_ap": float(cv_ap),
        "test_ap": float(test_ap),
        "cv_base_rate": cv_base,
        "test_base_rate": test_base,
    }

    return metrics


def main():
    # load the model data 
    df = pd.read_csv("./data/evaluation/merops_proteases_final_model_data.tsv", sep="\t")
    # df = pd.read_csv("./data/evaluation/kinhub_kinase_model_data.tsv", sep="\t")
    # df.rename(columns={'label': 'class'}, inplace=True)
    model_train_df, test_df, summary_first = protein_disjoint_split(df, verbose=True)
    
    out_dir = "./preprocessing/logreg_protein_disjoint"
    os.makedirs(out_dir, exist_ok=True)
    
    feature_cols = ['pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit']
    label_col = "class"
    
    # now k-fold cross validate on train df 
    cv_results = protein_disjoint_kfold_thr_cv(
        df = model_train_df,
        feature_cols= feature_cols,
        label_col = label_col,
        q_col = "q",
        t_col = "t",
        positive_label = 1,
        n_splits = 10,
        random_state = 42,
        verbose = True
    )
    
    best_thr = cv_results["optimized_threshold"]
    print("Optimized threshold from CV:", best_thr)
    
    
    # fit final model and test metrics 
    final_model, test_metrics, test_score = fit_final_model_and_test(
        train_df = model_train_df,
        test_df = test_df,
        feature_cols = feature_cols,
        threshold = best_thr,
        label_col="class",
    )
    y_test = test_df["class"].astype(int).values
    
    pr_metrics = plot_pr_curve_cv_test(
        cv_y_true=cv_results["oof_true"],
        cv_y_score=cv_results["oof_score"],
        test_y_true=y_test,
        test_y_score=test_score,
        savepath="./figures/pr_curve_kinhub_cv_test.png",
    )
    
    print(test_metrics)
    
    # # save the final model 
    # joblib.dump(final_model, "./models/logreg_kinhub_kfold_cv.joblib")
    
    # pooled_cv_metrics = cv_results["pooled_cv_metrics"]
    # # save summary first and test_metrics as json file 
    # with open(os.path.join(out_dir, "kinhub_kfold_cv_info.json"), "w")as f:
    #     json.dump({"split_summary": summary_first, "pooled cv metrics": cv_results["pooled_cv_metrics"], "metrics": test_metrics}, f, indent=2)
    
    # # save train and test df as tsv file 
    # model_train_df.to_csv(os.path.join(out_dir, "kinhub_train_kfold_cv.tsv"),sep="\t", index=False)
    # test_df.to_csv(os.path.join(out_dir, "kinhub_test_kfold_cv.tsv"),sep="\t", index=False)
       
if __name__ == "__main__":
    main()

