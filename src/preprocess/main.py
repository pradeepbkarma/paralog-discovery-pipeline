import pandas as pd  

from src.utilis.eval_reciprocal_filter import filterData
from src.utilis.integrated_homology import Integrated_Homologs

class Config:
    blast = "./data/raw/blast_all_true_paralogs_coverage.tsv"
    mmseqs = "./data/raw/mmseq_true_paralogs.csv"
    fs = "./data/raw/foldseek_true_paralogs_tmscore.csv"
    prost = "./data/raw/prost_paralogs_with_qcoverage.tsv"
    

def main():
    
    # load data 
    blast_df = pd.read_csv(Config.blast, sep="\t")
    
    ''' 
    rename columns accordingly that we use in regression model
    feature_cols = 
    ['pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit']
    '''
    blast_df.rename(columns={"qseqid": "q", "sseqid": "t", "e-val": "evalue"}, inplace = True)
    # print(blast_df.columns)
    
    mmseqs_df = pd.read_csv(Config.mmseqs, sep="\t")
    mmseqs_df.rename(columns={"qseqid": "q", "sseqid": "t"}, inplace = True)
    # print(mmseqs_df.columns)
    
    foldseek_df = pd.read_csv(Config.fs, sep="\t")
    # print(foldseek_df.columns)
    foldseek_df.rename(columns={"qseqid": "q", "sseqid": "t", "qtmscore": "q_tm", "stmscore": "t_tm"}, inplace = True)
    
    prost_df = pd.read_csv(Config.prost, sep="\t")
    # print(prost_df.columns)
    prost_df.rename(columns={"qseqid": "q", "sseqid": "t", "e-val": "evalue", "prost score": "p_score"}, inplace = True)
    
    # make class object for each method 
    blast_obj = filterData(blast_df, q_col = "q", t_col = "t", eval_col = "evalue")
    mmseqs_obj = filterData(mmseqs_df, q_col = "q", t_col = "t", eval_col = "evalue")
    fs_obj = filterData(foldseek_df, q_col = "q", t_col = "t", eval_col = "evalue")
    prost_obj = filterData(prost_df, q_col = "q", t_col = "t", eval_col = "evalue") 
    
    blast_filter = blast_obj.filter_by_reciprocal_hits()
    mmseqs_filter = mmseqs_obj.filter_by_reciprocal_hits()
    fs_filter = fs_obj.filter_by_reciprocal_hits()
    prost_filter = prost_obj.filter_by_reciprocal_hits()
    
    # print the number of hits before and after filtering for each method
    print(f"blast: prev hit: len: {len(blast_df)}, filtered hit: len: {len(blast_filter)}")
    print(f"mmseqs: prev hit: len: {len(mmseqs_df)}, filtered hit: len: {len(mmseqs_filter)}")
    print(f"foldseek: prev hit: len: {len(foldseek_df)}, filtered hit: len: {len(fs_filter)}")
    print(f"prost: prev hit: len: {len(prost_df)}, filtered hit: len: {len(prost_filter)}") 
    
    
    # save the filtered dataframes as tsv files 
    blast_filter.to_csv("./data/interim/blast_filtered.tsv", sep="\t", index=False)
    mmseqs_filter.to_csv("./data/interim/mmseqs_filtered.tsv", sep="\t", index=False)
    fs_filter.to_csv("./data/interim/foldseek_filtered.tsv", sep="\t", index=False)
    prost_filter.to_csv("./data/interim/prost_filtered.tsv", sep="\t", index=False)
    
    
    # get the integrated homolog dataframe for all data 
    integrated_obj = Integrated_Homologs(blast_filter, mmseqs_filter, fs_filter, prost_filter)
    merged_df = integrated_obj.merge_dataframes()
    merged_df = integrated_obj.add_method_list_column(merged_df)    
    
    # save the merged dataframe as tsv file 
    merged_df.to_csv("./data/processed/integrated_homologs_human_proteome.tsv", sep="\t", index=False)
    
    print(len(merged_df))
    print(merged_df.head())
    

if __name__ == "__main__":
    main()