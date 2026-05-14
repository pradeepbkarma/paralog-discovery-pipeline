#####################################
HEAD
use the following code to predict using logreg model 

    for instance using proteases model -- threhold is 0.47 
Use the following code to predict using a logreg model 

    for using the proteases model -- threshold is 0.47 
    for using the kinase model -- threshold is 0.52

    python -m src.model.predict_logistic_regression --model "./logreg_models/logreg_merops_kfold_cv.joblib" --input "./data/processed/proteases_model_data_for_prediction.tsv" --output "./results/proteases_logreg_predicted.tsv" --threshold 0.47

##########################################################################

Command lines to create custom databases for four different methods 

Install the respective tools before starting the following commands 

Running MMseqs 
mmseqs createdb examples/DB.fasta targetDB
mmseqs createindex targetDB tmp
mmseqs easy-search examples/QUERY.fasta targetDB alnRes.m8 tmp


Running Blast 

makeblastdb -in proteins.fasta -dbtype prot  - out proteins_db 
# run all-vs-all blastp 
Blastp -query proteins.fasta -db proteins_db -out all_vs_all.tsv -evalue 1e-5 -num_threads 16 -outfmt “6 std”
# to add header to the generated file, you can run following command line in linux 
echo -e "qseqid	sseqid	pident	length	mismatch	gapopen	qstart	qend	sstart	send	evalue	bitscore" > header.txt
cat header.txt all_vs_all.tsv > all_vs_all_with_header.tsv

# Running PROST 
prost.py makedb proteins.fasta protein_db.prdb
prost.py search --thr 0.01 --jobs 8 protein.prdb  protein.prdb prost_all_v_all_results


# Running Foldseek
# fetch all the AlphaFold structures for human from AlphaFold database if you want to rerun the pipeline 
foldseek createdb ./data/pdbs/  targetDB
# targetDB is the path where you want to save your database 
foldseek createindex targetDB tmp 
foldseek easy-search targetDB targetDB output_results.m8 tmpFolder --format-output “query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits, alntmscore, qtmscore, ttmscore” 

############################################################################

Once the method-specific all-vs-all homolog search is done, data preprocessing, model development, and analysis can be done subsequently. 

1. Preprocessing --> filtering homolog pairs by reciprocal hits and e-value
         --> integrate homologs from 4 different methods 
2. utilis --> functions and class for data preparation for model training and prediction.
3. Model --> model training and prediction 
4. Post processing --> data preparation for model training and prediction 





