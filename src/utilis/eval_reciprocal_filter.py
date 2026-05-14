import pandas as pd
import numpy as np 


class filterData:
    def __init__(self, df:pd.DataFrame, q_col: str, t_col:str, eval_col:str, eval:float = 0.01):
        self.df = df
        self.q_col = q_col
        self.t_col = t_col
        self.eval_col = eval_col
        self.eval = eval
     
     
    def filter_by_reciprocal_hits(self):
        df = self.df[self.df[self.eval_col] < self.eval].copy()
        
        pairs = set(zip(df[self.q_col], df[self.t_col]))
        
        mask = [(t, q) in pairs for q, t in zip(df[self.q_col], df[self.t_col])]
        return df[mask].copy()
        
    # def filter_by_reciprocal_hits(self):
    #     # filter the dataframe by reciprocal hits 
    #     # for each row of q-t pair, check if there is a reciprocal hit of t-q pair with evalue < self.eval
    #     reciprocal_hits = self.df[self.df[self.eval_col] < self.eval].copy()
        
    #     def is_reciprocal(row):
    #         q, t = row[self.q_col], row[self.t_col]
    #         reciprocal = reciprocal_hits[(reciprocal_hits[self.q_col] == t) & (reciprocal_hits[self.t_col] == q)]
    #         return not reciprocal.empty
        
    #     reciprocal_hits['reciprocal'] = reciprocal_hits.apply(is_reciprocal, axis=1)
        
    #     # return the filtered dataframe with only reciprocal hits
    #     return reciprocal_hits[reciprocal_hits['reciprocal']].drop(columns=['reciprocal'])