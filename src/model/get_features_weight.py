import numpy as np
import pandas as pd 
import joblib

def get_logreg_feature_contributions(pipeline, feature_cols, decimals: int=4):
    
    logreg = pipeline.named_steps["logreg"]
    
    coef = logreg.coef_.ravel()
    intercept = float(logreg.intercept_[0])
    
    df = pd.DataFrame({
        "feature": feature_cols,
        "coef": coef,
        "abs_coef": np.abs(coef),
        "odds_ratio_per_1sd": np.exp(coef), #since scalar -> 1 unit == 1 SD
        "direction": np.where(coef >= 0, "increases P(class=1)", "decreases P(class=1)"),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    num_cols = ['coef', 'abs_coef', 'odds_ratio_per_1sd']
    df[num_cols] = df[num_cols].round(decimals)
    intercept = round(intercept, decimals)
    
    return intercept, df 


model = joblib.load("./models/logreg_merops_kfold_cv.joblib")
feature_cols = ['pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit']
intercept, contribute = get_logreg_feature_contributions(model, feature_cols)

print(contribute.to_string(index=False))

contribute.to_csv("./data/processed/logreg_feature_contribution_merops_kfcv.tsv", sep="\t", index=False)



# notes:
"""
all inputs were standardized, so coefficients compare effects size per 1 SD 


"""