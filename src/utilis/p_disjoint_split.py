# load packages 

import pandas as pd 
import numpy as np
import networkx as nx
from typing import Tuple, Dict, Any, Set, List
import random 


'''  
For the given dataset, 
    make protein-disjoint split
    target about 20% of rows in the holdout set 
    target about 15% of all positive rows in the holdout set 

'''

def protein_disjoint_split(
    df: pd.DataFrame,
    q_col: str = "q",
    t_col: str = 't',
    class_col: str = "class",
    positive_label = 1,
    target_frac_a: float = 0.60,
    weight_proteins: float = 1.0,
    weight_pos: float = 3.0,
    verbose:bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    
    required_cols = {q_col, t_col, class_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    work_df = df.copy().reset_index(drop=True)
    # make the list of all q and t
    all_proteins = set(work_df[q_col]).union(set(work_df[t_col]))
    
    pos_df = work_df[work_df[class_col] == positive_label].copy()
    
    # build graph only from positive pairs 
    G = nx.Graph()
    G.add_nodes_from(all_proteins) # includes isolated proteins too
    G.add_edges_from(pos_df[[q_col, t_col]].itertuples(index=False, name=None))
    
    # connected components 
    components = list(nx.connected_components(G))
    
    # sort largest for greedy balancing 
    components = sorted(components, key=len, reverse=True)
    
    # precomputed positive rows per component 
    comp_info = []
    for comp in components:
        comp_set = set(comp)
        comp_pos_mask = (
            pos_df[q_col].isin(comp_set) &
            pos_df[t_col].isin(comp_set)
        )
        comp_pos_rows = int(comp_pos_mask.sum())
        comp_info.append({
            "proteins": comp_set,
            "n_proteins": len(comp_set),
            "n_pos_rows": comp_pos_rows
        })
    
    total_pos = int((work_df[class_col] == positive_label).sum())
    
    total_proteins = len(all_proteins)
    
    
    
    target_prot_a = target_frac_a * total_proteins
    target_pos_a = 0.8 * total_pos
    
    # Initialize with largest and second largest component 
    set_a = set(comp_info[0]["proteins"])
    set_b = set(comp_info[1]["proteins"])
    
    prot_a = comp_info[0]["n_proteins"]
    prot_b = comp_info[1]["n_proteins"]

    pos_a = comp_info[0]["n_pos_rows"]
    pos_b = comp_info[1]["n_pos_rows"]
    
    remaining = comp_info[2:]
    
    def assignment_score(new_prot_a, new_pos_a):
        prot_term = abs(new_prot_a - target_prot_a) / max(target_prot_a, 1)
        pos_term = abs(new_pos_a - target_pos_a) / max(target_pos_a, 1)
        return weight_proteins * prot_term + weight_pos * pos_term
    
    for comp in remaining:
        n_prot = comp["n_proteins"]
        n_pos = comp["n_pos_rows"]

        score_if_a = assignment_score(prot_a + n_prot, pos_a + n_pos)
        score_if_b = assignment_score(prot_a, pos_a)

        if score_if_a <= score_if_b:
            set_a.update(comp["proteins"])
            prot_a += n_prot
            pos_a += n_pos
        else:
            set_b.update(comp["proteins"])
            prot_b += n_prot
            pos_b += n_pos
    
    # Build final row masks
    a_mask = work_df[q_col].isin(set_a) & work_df[t_col].isin(set_a)
    b_mask = work_df[q_col].isin(set_b) & work_df[t_col].isin(set_b)
    cross_mask = ~(a_mask | b_mask)

    df_a = work_df[a_mask].copy()
    df_b = work_df[b_mask].copy()
    dropped_df = work_df[cross_mask].copy()

    # Leakage check
    proteins_a = set(df_a[q_col]).union(set(df_a[t_col]))
    proteins_b = set(df_b[q_col]).union(set(df_b[t_col]))
    overlaps = proteins_a.intersection(proteins_b)

    if overlaps:
        raise ValueError(f"Data leakage: {list(overlaps)[:10]}")
    
    
    summary = {
        "n_total_proteins": len(all_proteins),
        "n_proteins_a": len(set_a),
        "n_proteins_b": len(set_b),
        "rows_a": len(df_a),
        "rows_b": len(df_b),
        "rows_dropped": len(dropped_df),
        "a_pos": int((df_a[class_col] == positive_label).sum()),
        "b_pos": int((df_b[class_col] == positive_label).sum()),
        "dropped_pos": int((dropped_df[class_col] == positive_label).sum()),
    }

    if verbose:
        print("Protein disjoint split by balanced positive components")
        print(f"Total proteins: {summary['n_total_proteins']}")
        print(f" proteins in set a: {summary['n_proteins_a']}")
        print(f" proteins in set b: {summary['n_proteins_b']}")
        print(f"total rows in a: {summary['rows_a']}")
        print(f"total rows in b: {summary['rows_b']}")
        print(f"dropped cross rows: {summary['rows_dropped']}")
        print(f"total number of positive pairs in a: {summary['a_pos']}")
        print(f"total number of positive pairs in b: {summary['b_pos']}")
        print(f"positive pairs dropped: {summary['dropped_pos']}")

    return df_a, df_b, summary
    
    # set_a : Set[Any] = set()
    # set_b : Set[Any] = set()
    
    # for comp in components:
    #     if len(set_a) < target_n_a:
    #         size_if_a = abs((len(set_a) + len(comp)) - target_n_a)
    #         size_if_b = abs(len(set_a) - target_n_a)
            
    #         if size_if_a <= size_if_b:
    #             set_a.update(comp)
    #         else:
    #             set_b.update(comp)
    #     else:
    #         set_b.update(comp)
            
    # # if one set all proteins being fully connected 
    # if len(set_a) == 0 or len(set_b) == 0:
    #     raise RuntimeError("Could not form non-empty disjoint sets")
    
    # # Build row masks from the FULL dataframe 
    # a_mask = work_df[q_col].isin(set_a) & work_df[t_col].isin(set_a)
    # b_mask = work_df[q_col].isin(set_b) & work_df[t_col].isin(set_b)
    # cross_mask = ~(a_mask | b_mask)
    
    # df_a = work_df[a_mask].copy()
    # df_b = work_df[b_mask].copy()
    # dropped_df = work_df[cross_mask].copy()
    
    # # final leakage check 
    # proteins_a = set(df_a[q_col]).union(set(df_a[t_col]))
    # proteins_b = set(df_b[q_col]).union(set(df_b[t_col]))
    # overlaps = proteins_a.intersection(proteins_b)
    
    # if overlaps:
    #     raise ValueError(f"Data leakage: {overlaps}")
    
    # summary = {
    #     'n_total_proteins': len(all_proteins),
    #     "n_proteins_a": len(set_a),
    #     "n_proteins_b": len(set_b),
    #     "rows_a": len(df_a),
    #     "rows_b": len(df_b),
    #     "a_pos": len(df_a[df_a[class_col] == positive_label]),
    #     "b_pos": len(df_b[df_b[class_col] == positive_label])
        
    # }    
    # if verbose:
    #     print("Protein disjoing split by positive connected comp")
    #     print(f"Total proteins: {summary['n_total_proteins']}")
    #     print(f" proteins in set a: {summary['n_proteins_a']}")
    #     print(f" proteins in set b: {summary['n_proteins_b']}")
    #     print(f"total rows in a: {summary['rows_a']}")
    #     print(f"total rows in b: {summary['rows_b']}")
    #     print(f"total number of positive pairs in a: {summary['a_pos']}")
    #     print(f"total number of positive pairs in b: {summary['b_pos']}")
        
    # return df_a, df_b, summary
    
    