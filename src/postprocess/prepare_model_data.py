import pandas as pd 

from src.utilis.model_val_imputation import ModelPrepData   



class Config:
    homolog_data = "./data/processed/integrated_homologs_human_proteome.tsv"
    
    protein_data = "./data/interim/kinase_swissprot_ids.txt"

    truth_data = "./data/raw/kinhub_label_data.tsv"

def main():
    
    integrated_df = pd.read_csv(Config.homolog_data, sep="\t")
    protein_df = pd.read_csv(Config.protein_data, sep="\t", header=None, names=["id"])
    
    ref_ids = set(protein_df["id"])
    print(f"Number of reference proteins: {len(ref_ids)}")
    
    filtered = integrated_df[integrated_df["q"].isin(ref_ids)]
    
    print(len(filtered))
    
    novel_set = set(filtered['t']) - ref_ids
    print(f"Number of novel proteins: {len(novel_set)}")
    # for 536 protesaes --> 1305 novel homologs from integrated methods 
    
    # print(filtered.columns)
    
    # get imputed data for model 
    model_data = ModelPrepData(filtered, feature_cols=['pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit'])
    model_data.refine_features()
    imputed_df = model_data.impute_missing_values()
    imputed_df.reset_index(drop=True, inplace=True)
    
    print(imputed_df.head())
    # save the imputed dataframe as tsv file
    imputed_df.to_csv("./data/processed/kinase_model_data_for_prediction.tsv", sep="\t", index=False)
    
    # if the data is for model training append truth data for model training 
    label_data = pd.read_csv(Config.truth_data, sep="\t")
    training_data = imputed_df.merge(label_data, on = ['q', 't'], how="left")
    # save training data
    # training_data.to_csv("/path/to/folder.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()