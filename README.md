**Author words**
GMM&GM api&bayesianGM&GMM model slection the scikit learn provide the code baseline
The customer sgementation came from the upstream repo - https://github.com/tuntufye-mwakaje/ecommerce-em-deep-recommendation?utm_source=chatgpt.com

however, upstream still in solid probability
literacy ref: A Review on Customer Segmentation Methods for Personalized Customer Targeting in E-Commerce Use Cases
client&cate + kmeans for group + rfm for feature 
Customer Segmentation Using an Extended RFM Model and Clustering Algorithms in E-Commerce
which has 6 degree for my feature engineering

Further some more froniter investigation: 
Efficient Personalization in E-Commerce: Leveraging Universal Customer Representations with Embeddings
vectorize the customer & matrix for calculating customer behaviors

A Comparative Analysis of LLM-Based Customer Representation Learning Techniques
they trained model for customer & behavior; what unfortunately, that their data is lab-limited - :(

The Customer Journey as a Source of Information
the one i think most potential but also most thin - bayesian as the predication model is a good attempt

Uncovering Customer Preference Heterogeneity from Online Reviews via Multi-dimensional Clustering
pretty practical one - but only for reading ref not even close in 

and one more for hand-typing
pymc-labs/pymc-marketing
its not for gmm seg but its the baseline for the model's prediction - they use BG/NBD/gamma-gamma/mixed logit/bayesian blp for investigation





# Online Retail Customer Profiling with Extended RFM and GMM

This empirical study uses UCI Online Retail transactions to build customer-level Extended RFM features and estimate Gaussian mixture segments with posterior membership probabilities. The Python and MATLAB versions fit their own GMMs on the same customer snapshots and compare model selection, segment stability, and assignment uncertainty. [Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)

## External validation on Katcher’s 2023 transactions

The frozen UCI models were tested on 35,960 later customers for 28-day repeat purchases. In the top 10% of customers, 41.3% of the GMM shortlist and 64.2% of the shortlist ranked by historical order count paid again. The overall observed rate was 20.8%. [Report](external_validation/results/REPORT.md) · [Reproduction instructions](external_validation/README.md)

## Reproduce

Run these commands from this directory using the Python environment versions in [requirements.txt](requirements.txt).

```powershell
python -B data_pipeline.py
python -B model_pipeline.py --workers 3
python -B model_pipeline.py --temporal
python -B visualize.py
matlab -wait -batch "verify_matlab"
python -B make_report.py
```

The commands above reproduce the [Python-backed study](results/research_report.md).
For the [MATLAB-backed study](results/matlab/STUDY.md), first generate the same prepared
snapshots and Python outputs. Then run the commands below with the actual MATLAB installation
directory. Use a Python version compatible with the MATLAB Engine shipped in that installation.

```powershell
python -B run_matlab_study.py --matlab-root '<MATLAB installation directory>' --workers 2
python -B compare_backends.py
```

The MATLAB version independently fits GMM candidates and selected models, calculates posteriors,
and refits the temporal and bootstrap models in MATLAB. Both versions share data preparation,
preprocessing, evaluation, the K-Means reference baseline and visualization. The MATLAB EM
implementation follows the scikit-learn GaussianMixture algorithm at tag 1.9.1, with MATLAB
initialization and numerical routines. [Source reference](https://github.com/scikit-learn/scikit-learn/tree/1.9.1/sklearn/mixture) ·
[Upstream license](matlab/SCIKIT_LEARN_LICENSE)

The original download and its extracted workbook are stored in `data/raw/`. The data-stage checks both SHA-256 digests and the archive member before reading the workbook. For an independent copy, use the download on [UCI dataset 352](https://archive.ics.uci.edu/dataset/352/online+retail), retain the original filenames, and extract the workbook byte-for-byte. See [source details](SOURCE.md).

The Python analysis covers cleaning, feature aggregation, the model grid, profiles, stability, and visuals. The MATLAB script uses Statistics and Machine Learning Toolbox to reproduce probabilities, scores, and an EM refit on the real RFM4 feature matrix. Python process workers run locally. The raw workbook and customer-level tables are regenerated locally. The checked-in results are research reports and aggregate outputs.

## Results map

| Output | Location |
|---|---|
| Research synthesis and limitations | [results/research_report.md](results/research_report.md) |
| Auditable row accounting | [results/cleaning_report.md](results/cleaning_report.md) |
| Transaction and customer EDA | [results/eda_report.md](results/eda_report.md) |
| Grid, sensitivity and temporal validation | [results/model_selection_report.md](results/model_selection_report.md) |
| Feature definitions and evidence types | [FEATURES.md](FEATURES.md) |
| Feature matrix and model inputs | results/tables/customer_features.csv (generated locally) |
| Main hard assignments and posterior membership | RFM4 assignments (generated locally) · RFM4 membership (generated locally) |
| Five-feature hard assignments and posterior membership | RFM5 assignments (generated locally) · RFM5 membership (generated locally) |
| Hard and posterior-weighted profiles | [RFM4 profiles](results/tables/rfm4_all_profiles.csv) · [RFM5 profiles](results/tables/rfm5_eligible_profiles.csv) |
| Figures | [results/figures/](results/figures/) |

Segment IDs are local to each fit. Blank cells denote unavailable values. Customer IDs are the pseudonymous identifiers distributed by UCI.
