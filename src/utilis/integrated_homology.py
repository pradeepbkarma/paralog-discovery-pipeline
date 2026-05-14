import pandas as pd 



'''  
1. input :
    -filtered df from each methods 
    -pick necessary columns from each method 
    'pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit'
2. merge the dataframes on q -t pairs 
3. add a column for method list for each pair 
4. impute the missing values with 0 or values > threshold for methods with missing hits 

'''

class Integrated_Homologs:
    def __init__(self, blast_df, mmseqs_df, foldseek_df, prost_df):
        self.blast_df = blast_df
        self.mmseqs_df = mmseqs_df
        self.foldseek_df = foldseek_df
        self.prost_df = prost_df
        
    def merge_dataframes(self):
        blast_selected = self.blast_df[["q", "t", "evalue", "bitscore", "pident"]]
        mmseqs_selected = self.mmseqs_df[["q", "t", "evalue", "bitscore", "pident"]]
        foldseek_selected = self.foldseek_df[["q", "t", "q_tm", "t_tm"]]
        prost_selected = self.prost_df[["q", "t", "p_score"]]
        
        # merge the dataframes on q-t pairs 
        merged_df = pd.merge(blast_selected, mmseqs_selected, on=["q", "t"], how="outer", suffixes=("_blast", "_mmseqs"))
        merged_df = pd.merge(merged_df, foldseek_selected, on=["q", "t"], how="outer")
        merged_df = pd.merge(merged_df, prost_selected, on=["q", "t"], how="outer")
        
        # remove duplicates for q -t pairs if any 
        merged_df.drop_duplicates(subset= ["q", "t"], inplace=True)
        
        return merged_df
    
    def add_method_list_column(self, merged_df):
        # add a column for method list for each pair 
        method_list = []
        for index, row in merged_df.iterrows():
            methods = []
            if not pd.isna(row["evalue_blast"]):
                methods.append("blast")
            if not pd.isna(row["evalue_mmseqs"]):
                methods.append("mmseqs")
            if not pd.isna(row["q_tm"]):
                methods.append("fs")
            if not pd.isna(row["p_score"]):
                methods.append("prost")
            method_list.append(methods)
        
        merged_df["method_list"] = method_list
        
        return merged_df
  