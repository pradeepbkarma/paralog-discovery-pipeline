import os
import pandas as pd 
import subprocess 
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed


class Config:
    input_data = "./results/processed/putative_novel_kinases.tsv"
    fm_out = "./data/processed/kinases_fm_out/"
    pdb_dir = "../data/raw/HS_AF_PDB"
    max_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
    

def _run_foldmason(ref_id, tgt_id):
    ref_pdb = os.path.join(Config.pdb_dir, f"{ref_id}.pdb")
    tgt_pdb = os.path.join(Config.pdb_dir, f"{tgt_id}.pdb")
    
    pair = f"{ref_id}_{tgt_id}"
    # per q-t temp dir 
    tmp_pdb_dir = os.path.join(Config.fm_out, f"{pair}_pdb")
    os.makedirs(tmp_pdb_dir, exist_ok=True)
    tmp_work_dir = os.path.join(Config.fm_out, f"{pair}_work")
    os.makedirs(tmp_work_dir, exist_ok=True)
    
    fm_out = os.path.join(Config.fm_out, pair)
    # skip if final foldmason output already exists 
    if os.path.exists(fm_out):
        print(f"Skipping {pair}: output already exists")
        return
    
    try:
        shutil.copy2(ref_pdb, tmp_pdb_dir)
        shutil.copy2(tgt_pdb, tmp_pdb_dir)
    
    
        # run foldmason 
        cmd_fm = ["foldmason", "easy-msa", tmp_pdb_dir, fm_out, tmp_work_dir, "--report-mode", "1"]
        subprocess.run(cmd_fm, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        print(f"Done: {pair}")
                
    except subprocess.CalledProcessError as e:
        print(f"status failed for {pair}")
        if e.stderr:
            print(e.stderr.strip())
    except Exception as e:
        print(f"Failed for {pair}: {e}")
    
    finally:
        # remove the tmp dirs 
        shutil.rmtree(tmp_pdb_dir, ignore_errors=True)
        shutil.rmtree(tmp_work_dir, ignore_errors=True)
    

   
def main():
    os.makedirs(Config.fm_out, exist_ok=True)
    
    pair_data = pd.read_csv(Config.input_data, sep="\t")
    pair_df = pair_data[['q', 't']].drop_duplicates().reset_index(drop=True)
    
    # for each query target pair -> _run_foldmason in parallel way by chunking 
    with ThreadPoolExecutor(max_workers=Config.max_workers) as executor:
        futures = {
            executor.submit(_run_foldmason, row.q, row.t): (row.q, row.t)
            for row in pair_df.itertuples(index=False)
            }
        for i, future in enumerate(as_completed(futures), start=1):
            future.result()
            if i % 50 == 0 or i == len(futures):
                print(f"Completed {i}/{len(futures)} pairs")
    
    
if __name__ == "__main__":
    main()