import os 
import sys 
import argparse 
import numpy as np 
import pandas as pd 
import joblib



DEFAULT_FEATURE_COLS = ['pident', 'evalue', 'bitscore', 'q_tm', 'tm_gm', 'p_score', 'seq_hit', 'str_hit', 'prost_hit']

def parse_args():
    p = argparse.ArgumentParser(description="Predict class probabilities for future q, t pairs.")
    p.add_argument("--model", required=True, help="Path to saved sklearn Pipeline (.joblib).")
    p.add_argument("--input", required=True, help = "Input file containing q, t, and feature columns.")
    p.add_argument("--output", required=True, help="Output path to write predictions.")
    p.add_argument("--sep", default="\t", help="specify delimiter for input, output")
    p.add_argument("--threshold", type=float, default=0.9849, help="Threshold to convert proba -> label")
    p.add_argument("--chunksize", type=int, default=0)
    p.add_argument("--feature_cols", default="")
    return p.parse_args()


def get_feature_cols(arg_feature_cols: str):
    if arg_feature_cols.strip():
        return [c.strip() for c in arg_feature_cols.split(",") if c.strip()]
    return DEFAULT_FEATURE_COLS
 
def validate_input_columns(df:pd.DataFrame, feature_cols):
    needed = ['q', 't'] + list(feature_cols)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")
    
def predict_df(df:pd.DataFrame, model, feature_cols, threshold:float):
    
    validate_input_columns(df, feature_cols)
    
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    
    bad = X.isna().any(axis=1)
    out = df.copy()
    
    # drop rows with missing features 
    out = out.loc[~bad].copy()
    X = X.loc[~bad].copy()
    
    # print warning if any rows were dropped    if bad.any():
    print(f"WARNING: Dropping {bad.sum()} rows with missing or non-numeric features: {feature_cols}", file=sys.stderr)
    
    proba = model.predict_proba(X.values)[:, 1]
    # round proba to 4 decimal places for cleaner output
    proba = np.round(proba, 4)
    out["pred_proba"] = proba
    out["pred_label"] = (out["pred_proba"] >= threshold).astype(int)
    return out 


def main():
    args = parse_args()
    feature_cols = get_feature_cols(args.feature_cols)
    
    # load model 
    if not os.path.exists(args.model):
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        sys.exit(1)
    model = joblib.load(args.model)
    
    # Ensure output dir exists 
    out_dir = os.path.dirname(args.output) or "."
    os.makedirs(out_dir, exist_ok=True)
    
    # Chunked or full read
    if args.chunksize and args.chunksize > 0:
        # streaming mode
        reader = pd.read_csv(args.input, sep=args.sep, chunksize=args.chunksize)
        first = True
        total_in, total_out = 0, 0
        
        for chunk in reader:
            total_in += len(chunk)
            pred_chunk = predict_df(chunk, model, feature_cols, args.threshold)
            total_out += len(pred_chunk)
            
            pred_chunk.to_csv(
                args.output,
                sep=args.sep,
                index=False,
                mode="w" if first else "a",
                header = first
            )
            first = False
        print(f"Done. Read rows={total_in}, wrote rows={total_out}. Output={args.output}")
        
    else:
        df = pd.read_csv(args.input, sep=args.sep)
            
        pred = predict_df(df, model, feature_cols, args.threshold)
        pred.to_csv(args.output, sep=args.sep, index=False)
        print(f"Done. Read rows={len(df)}, wrote rows={len(pred)}. Output: {args.output}")
            
if __name__ == "__main__":
    main()

    