# load packages 
import os
import pandas as pd 
from Bio import SeqIO 
import re 
import ast
from typing import List, Optional

class Config:
    active_site_data = "./data/interim/human_kinase_known_ec_2_7_AND_2025_12_15.tsv"
    foldmason_out = "./data/processed/kinases_fm_out/"
    input_data = "./results/processed/putative_novel_kinases.tsv"
    


''' 
Input:
    1. active site information for references
    2. pairwise foldmason fasta for reference and target 
    
Output:
    predicted active site residues for reference 
    
'''


def process_AS(as_df):
    df = as_df[['Entry', 'Active site']]
    df["pos"] = (
        df["Active site"].fillna("").str.findall(r"ACT_SITE\s+(\d+)").apply(lambda xs: [int(x) for x in xs])
    )
    df.rename(columns={'Entry': 'q', 'pos': 'ref_pos'}, inplace=True)
    # convert the string literal 
    
    return df[['q', "ref_pos"]]

def get_msa_index(ref_seq_pos, ref_msa_seq):
    seq_pos_set = set(ref_seq_pos)
    msa_pos = []
    ref_aa = []
    seq_index = 0
    for index, aa in enumerate(ref_msa_seq, start=1):
        if aa != '-':
            seq_index += 1
            if seq_index in ref_seq_pos:
                msa_pos.append(index)
                ref_aa.append(aa)
    return msa_pos, ref_aa 

def get_tgt_residues(ref_msa_pos, tgt_seq):
    msa_pos_set = set(ref_msa_pos)
    tgt_pos = []
    tgt_aa = []
    seq_index = 0
    for index, aa in enumerate(tgt_seq, start=1):
        if aa != '-':
            seq_index += 1
        if index in msa_pos_set:
            if aa == '-':
                tgt_pos.append(None)
                tgt_aa.append(None)
            else:
                tgt_pos.append(seq_index)
                tgt_aa.append(aa)
                
    return tgt_pos, tgt_aa 
            
def merge_res_pos_str(res_str, pos_str):
    try:
        res_list = ast.literal_eval(res_str) if isinstance(res_str, str) else res_str
        pos_list = ast.literal_eval(pos_str) if isinstance(pos_str, str) else pos_str
        return " ".join(f"{r}{p}" for r, p in zip(res_list, pos_list) if p is not None)
    except (ValueError, TypeError):
        return None       

def get_predicted_AS_info(q_id, t_id, ref_pos):
    fa_name = f"{q_id}_{t_id}_aa.fa"
    fa_path = os.path.join(Config.foldmason_out, fa_name)
    
    # default empty row 
    out = {
        'q': q_id,
        't': t_id,
        'ref active site': None,
        'predicted active site': None
    }
    # if no known reference active site, return empty prediction field 
    if not isinstance(ref_pos, list) or len(ref_pos) == 0:
        return out
    
    # if fasta not found, keep row and return empty 
    if not os.path.isfile(fa_path):
        print(f"fasta not found for {fa_name}")
        return out
    
    ref_seq = None
    tgt_seq = None
    
    for records in SeqIO.parse(fa_path, "fasta"): 
        if records.id == q_id:
            ref_seq = str(records.seq)  
        elif records.id == t_id:
            tgt_seq = str(records.seq)
            
    # if either seq missing, keep row with empty prediction 
    if ref_seq is None or tgt_seq is None:
        print(f"No fa loaded for: {fa_name}")
        return out
    
    # map reference active site position to alignment column 
    ref_msa_pos, ref_aa = get_msa_index(ref_pos, ref_seq)
    
    # map those alignment column into target sequence positions 
    tgt_pos, tgt_aa = get_tgt_residues(ref_msa_pos, tgt_seq)
    
    ref_as = merge_res_pos_str(ref_aa, ref_pos)
    tgt_as = merge_res_pos_str(tgt_aa, tgt_pos)
    
    out['q'] = q_id
    out['t'] = t_id
    out['ref active site'] = ref_as
    out['predicted active site'] = tgt_as
    
    return out
    

def filter_conserved_catalytic_residues(
    df: pd.DataFrame, 
    ref_col: str = "ref active site",
    pred_col: str = "predicted active site",
    keep_order: bool = False,
    drop_missing: bool = True,
) -> pd.DataFrame:
    
    def extract_residue_letters(site: Optional[str]) -> Optional[List[str]]:
        if pd.isna(site):
            return None
        
        site = str(site).strip()
        if not site:
            return None
        
        # Extract leading residues from sites 
        tokens = site.split()
        residues = []
        for token in tokens:
            m = re.match(r"([A-Za-z]+)", token)
            if m:
                residues.append(m.group(1).upper())
        
        return residues if residues else None
    
    def is_conserved(ref_site: Optional[List[str]], pred_site: Optional[List[str]]) -> bool:
        
        ref_res = extract_residue_letters(ref_site)
        pred_res = extract_residue_letters(pred_site)
        
        if ref_res is None or pred_res is None:
            return not drop_missing
        
        if len(ref_res) != len(pred_res):
            return False
        
        if keep_order:
            return ref_res == pred_res
        
        return sorted(ref_res) == sorted(pred_res)
    
    mask = df.apply(
        lambda row: is_conserved(row[ref_col], row[pred_col]),
        axis = 1
    )
    
    return df[mask].copy()
      
def main():
    as_df = pd.read_csv(Config.active_site_data, sep="\t")
    # print(as_df.columns)
    
    as_info = process_AS(as_df)
 
    
    input_df = pd.read_csv(Config.input_data, sep="\t")
    pair_df = input_df[['q', 't']]
    
    ref_as_merged = pair_df.merge(as_info, how="left", on = ['q'])
    # print(len(ref_as_merged))
    
    # predict active site and update rows 
    results = []
    for _, row in ref_as_merged.iterrows():
        qid = row['q']
        tid = row['t']
        ref_pos = row['ref_pos']
    
        summary = get_predicted_AS_info(qid, tid, ref_pos)    
        results.append(summary)
    
    df = pd.DataFrame(results)
    # print(df.head())
    
    
    merged = df.merge(input_df, how='left', on=['q', 't'])
    merged.to_csv("./results/processed/putative_kinases_as_predicted.tsv", sep="\t", index=False)
    
    # check if they have conserved catalytic residues 
    conserved_df = filter_conserved_catalytic_residues(df=merged, keep_order=True)
    
    # some analysis on the result 
    filtered = conserved_df[conserved_df['predicted active site'].notna() &
                      (conserved_df['predicted active site'].astype(str).str.strip() != '')
                      ]
    print(len(filtered))
    
    # putative novel kinases with high rmsip and predicted active-site residues 
    novel_candidates = set(filtered['t'])
    print(len(novel_candidates))
    
    # save filtered ones 
    filtered.to_csv("./results/processed/putative_kinases_as_conserved.tsv", sep="\t", index=False)
    # print(putative_kinases)
    # print(set(filtered['predicted active site']))
    
    # total 13 novel kinases with predicted active sites 
    
if __name__=="__main__":
    main()
