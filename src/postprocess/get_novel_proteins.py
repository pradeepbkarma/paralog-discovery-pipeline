import pandas as pd 
import os 
import numpy as np 




class config:
    predicted_data = "./results/kinases_logreg_predicted.tsv"
    ref_protein_data = "./data/interim/kinase_swissprot_ids.txt"

    
def main():
    predicted_df = pd.read_csv(config.predicted_data, sep="\t")
    
    similar_df = predicted_df[predicted_df["pred_label"] == 1].copy()
    
    ref_df = pd.read_csv(config.ref_protein_data, sep="\t", header=None, names=["id"])
    ref_ids = set(ref_df["id"])
    print(f"Number of reference proteins: {len(ref_ids)}")
    
    novel_proteins = set(similar_df["t"]) - ref_ids 
    print(f"Number of novel proteins predicted as paralogs: {len(novel_proteins)}")
    
    novel_df = similar_df[similar_df["t"].isin(novel_proteins)].copy()
    
    # save the novel proteins dataframe as tsv file
    novel_df.to_csv("./results/putative_novel_kinases.tsv", sep="\t", index=False)
    
    
    
   
if __name__ == "__main__":
    main()  