import pandas as pd
import numpy as np 
from typing import List, Set


class ModelPrepData:
    def __init__(self, df:pd.DataFrame, feature_cols:List[str]):
        self.df = df 
        self.feature_cols = feature_cols
        
    def refine_features(self):
        df = self.df.copy()
        df['tm_gm'] = round(np.sqrt(df['q_tm'] * df['t_tm']), 4)
        df["evalue"] = df[["evalue_blast", "evalue_mmseqs"]].min(axis=1)
        df["bitscore"] = df[["bitscore_blast", "bitscore_mmseqs"]].max(axis=1)
        df["pident"] = df[["pident_blast", "pident_mmseqs"]].max(axis=1)
        
        # keep only desired columns 
        df = df[["q", "t", "evalue", "bitscore", "pident", "q_tm", "t_tm","tm_gm", "p_score", "method_list"]].copy()
        self.df = df.copy()
        return self.df
    
    def impute_missing_values(self):
        df = self.df.copy()
        
        # seq_hits -> if evalue, bitscore, pident are missing, then 0 else 1
        df['seq_hit'] = np.where(df['evalue'].isna() | df['bitscore'].isna() | df['pident'].isna(), 0, 1)
        df['str_hit'] = np.where(df['q_tm'].isna() | df['tm_gm'].isna(), 0, 1)
        df['prost_hit'] = np.where(df['p_score'].isna(), 0, 1)
        
        # fill with baseline thresholds values for missing data 
        fill_map = {
            'pident': 0.0,
            'evalue': 0.001,
            'bitscore': 0.0,
            'q_tm': 0.2,
            't_tm': 0.2,
            'tm_gm': 0.2,
            'p_score': 6900.0,
        }
        
        # fill the missing values with the fill_map 
        df_filled = df.fillna(fill_map)
        
        # check if all the feature columns are present in the filled dataframe
        for col in self.feature_cols:
            if col not in df_filled.columns:
                raise ValueError(f"Column {col} is missing in the filled dataframe")
        return df_filled
    
        