import pandas as pd 
import numpy as np 
import os, re
from bs4 import BeautifulSoup 

class Config:
    kinase_html = "./data/raw/kinases.html"


def generate_table_from_html(html_file):
    tables = pd.read_html(html_file)
    
    df = max(tables, key=lambda x: x.shape[0] * x.shape[1]).copy()
    
    # clean column names 
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]
    
    # refining text 
    rename_map = {}
    for c in df.columns:
        if c.lower().startswith("manning"):
            rename_map[c] = "Manning Name"
        elif c.lower().startswith("hgnc"):
            rename_map[c] = "HGNC Name"
    df = df.rename(columns=rename_map)
    
    # ensure uniprotID is plain accession 
    if "UniprotID" in df.columns:
        df["UniprotID"] = df["UniprotID"].astype(str).str.strip()
        
    return df


def main():
    html_file = Config.kinase_html
    df = generate_table_from_html(html_file)
    filtered = df[~df['Group'].isin(["Atypical", "Other"])]

    # make truth data from this group level membership 
    # # map uniprotID to group
    uniprot_to_group = dict(zip(filtered['UniprotID'], filtered['Group']))
    
    # # make pairwise combinations of uniprotIDs
    uniprot_ids = list(uniprot_to_group.keys())
    pairs = list(itertools.combinations(uniprot_ids, 2))
    
    # # create a dataframe for pairs and a column called class indicating if they are in the same group
    pair_df = pd.DataFrame(pairs, columns=['q', 't'])
    pair_df['class'] = pair_df.apply(lambda row: 1 if uniprot_to_group[row['q']] == uniprot_to_group[row['t']] else 0, axis=1)

    # save this truth data 
    pair_df.to_csv("./data/raw/kinhub_label_data.tsv", sep="\t", index=False)

    





if __name__=="__main__":
    main() 
