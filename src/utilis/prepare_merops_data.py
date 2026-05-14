import pandas as pd 
import numpy as np
from collections import defaultdict
from itertools import combinations
from Bio import SeqIO
import os
import re
from collections import Counter
from typing import List, Tuple, Dict, Set, Optional

class Config:
    merops_fasta = "./data/raw/merops_clans_human_cleaned.fa"
    
subtypes_dict = {'A': 'Aspartic', 
                 'C': 'Cysteine', 
                 'G': 'Glutamic', 
                 'M': 'Metallo',
                 'N': 'Asparagine', 
                 'P': 'Mixed peptidase', 
                 'S': 'Serine', 
                 'T': 'Threonine', 
                 'U': 'Unknown'
                 }

def merops_fasta2df(fasta_file, subtypes_dict):
    rows = []
    for record in SeqIO.parse(fasta_file, "fasta"):
        header = record.description
        prot_id = record.id
        sequence = str(record.seq)
        seq_len = len(sequence)

        # skip pseudo / non-peptidase homologues
        hlow = header.lower()
        if "pseudogene" in hlow:
            continue
        if "non-peptidase homologues" in hlow:
            continue

        # --- Extract Source DB + Source ID ---
        # Example: "(Source: EMBL nucleotide AB020871)"
        source_db = "Unknown"
        source_id = None

        # Capture DB and optional trailing ID(s)
        m = re.search(r"Source:\s*([A-Za-z0-9_]+)(?:\s+([A-Za-z0-9_.:-]+))?", header)
        if m:
            source_db = m.group(1)
            source_id = m.group(2)  # may be None if header has no trailing ID

        # --- Extract clan from [A02.055] ---
        clan = None
        level = None
        bracket_m = re.search(r"\[([A-Za-z0-9]+\.[A-Za-z0-9]+)\]", header)
        if bracket_m:
            level = bracket_m.group(1)
            clan = level.split(".")[0]  # "A02" from "A02.055"
            

        clan_key = clan[0].upper() if clan else None
        subtype = subtypes_dict.get(clan_key, "Unknown") if clan_key else "Unknown"

        rows.append({
            "prot_id": prot_id,
            "source_id": source_id,   # <--- new column
            "clan": clan,
            "level": level,
            "subtype": subtype,
            "seq_len": seq_len,
            "Source": source_db,
            "sequence": sequence
        })

    # ensure column order (source_id right after prot_id)
    df = pd.DataFrame(rows)
    desired = ["prot_id", "source_id", "clan", "level", "subtype", "seq_len", "Source", "sequence"]
    return df[[c for c in desired if c in df.columns]]


def process_truth_data(qt_df: pd.DataFrame, clan_dict:Dict[str, str])-> pd.DataFrame:
    # print(qt_df.head())
    df = qt_df.copy()
    df['class'] = 0 # defalut 
    for idx, row in df.iterrows():
        q_clan = clan_dict.get(row['q'])
        t_clan = clan_dict.get(row['t'])
        # print(q_clan, t_clan)
        if q_clan is not None and q_clan == t_clan:
            df.at[idx, 'class'] = 1

    return df            

def process_level_truth(df, level_dict):
    data = df.copy()
    data['level_sim'] = 0
    for idx, row in data.iterrows():
        q_level = level_dict.get(row['q'])
        t_level = level_dict.get(row['t'])
        if q_level is not None and q_level == t_level:
            data.at[idx, "level_sim"] = 1
    
    return data

def main():

    merops_df = merops_fasta2df(Config.merops_fasta, subtypes_dict)

    # get merops that has source from uniprot 
    merops_uniprot = merops_df[merops_df['Source'] == 'UniProt']
    
    ids = set(merops_uniprot['source_id'])

    # make pair dataframe for quey and target 
    pairs = list(combinations(ids, 2))
    pair_df = pd.DataFrame(pairs, columns=["q", "t"])
    # pair_df.to_csv("./data/raw/merops_qt.txt", sep="\t", index=Flase)

    # map id to clan by dictionary 
    id_clan_dict = dict(zip(merops_uniprot['source_id'], merops_uniprot['clan']))
    
    # # map id to level by dictionary 
    # id_level_dict = dict(zip(merops_uniprot['source_id'], merops_uniprot['level']))
    
    clan_truth_df = process_truth_data(qt_df=pair_df, clan_dict=id_clan_dict)
    
    # # add level truth as well 
    # clan_level_truth_df = process_level_truth(clan_truth_df, id_level_dict)
    # # print(truth_df.head())
    
    # save truth data 
    clan_truth_df.to_csv("./data/raw/merops_clan_truth.tsv", sep="\t", index=False)
    print(f"total pairs: {len(clan_truth_df)}")
    print(clan_truth_df.head())
        
   
if __name__=="__main__":
    main() 