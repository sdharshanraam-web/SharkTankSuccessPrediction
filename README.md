# SharkTankSuccessPrediction
🦈 Shark Tank Startup Success Prediction

A beginner-friendly but portfolio-ready machine learning project that predicts whether a startup pitching on Shark Tank US goes on to be successful, using pitch details and deal terms as features.

📌 Project Overview

Every season, hundreds of entrepreneurs pitch their startups to the "Sharks" in exchange for investment. Some walk away with a deal and go on to thrive; others don't. This project treats that outcome as a binary classification problem: given information about a startup's pitch (industry, valuation, equity offered, investment requested, number of sharks involved, etc.), can we predict whether it will be successful?

The project deliberately sticks to classic, interpretable machine learning — no deep learning — because the goal is to demonstrate a clean, end-to-end ML workflow: data cleaning, feature engineering, model comparison, and evaluation, all of which are core data science skills relevant to internships and entry-level analyst/ML roles.

What this project demonstrates:

Real-world, messy tabular data handling (missing values, mixed types, inconsistent columns)
Thoughtful, defensible target variable construction (there's no ready-made "Success" label)
Feature engineering grounded in domain understanding of how the show works
Comparing multiple models fairly, using more than one metric
Explaining why a model predicts what it predicts (feature importance)
📊 Dataset

Source: Kaggle — Shark Tank US Dataset Size: 1,485 startup pitches, 53 raw columns Format: data/shark_tank_us.csv

Fields include episode/season info, startup industry, original ask amount and equity, valuation requested, whether a deal was received (Got Deal), the final deal terms if one happened (amount, equity, which sharks invested), founder demographics, and which sharks were on the panel that episode.

⚠️ The dataset is not redistributed in this repo — download it from Kaggle and place it at data/shark_tank_us.csv before running the notebook.

Target Variable — Success

This dataset has a clean, direct outcome column: Got Deal (1 = the entrepreneur received and accepted an offer, 0 = no deal). We use it directly as the target after dropping the 4 rows where it's missing — no proxy construction needed here.

⚠️ Data Leakage — and how it's handled

The dataset also contains ~25 columns that only get populated after a deal happens — Total Deal Amount, Deal Valuation, Number of Sharks in Deal, every per-shark Investment Amount/Investment Equity column, Loan, Royalty Deal, etc. Naively including these as features lets the model "see the answer" (their missingness alone gives away whether Got Deal = 1), which produces misleadingly high accuracy on paper but a model that couldn't actually predict anything useful before a real pitch happens. All such post-outcome columns are explicitly dropped in Section 4 of the notebook, leaving only information known before/during the pitch (industry, ask amount, valuation, equity offered, founder demographics, and panel composition).

🛠️ Features Used

All features are known before/during the pitch — nothing derived from deal outcomes.

Feature	Description
Equity_Offered	% equity the founder offered (Original Offered Equity)
Asking_Valuation	Valuation the founder asked for (Valuation Requested)
Requested_Investment_Amount	Amount of money originally requested (Original Ask Amount)
Industry_Encoded	Label-encoded pitch industry/category
Num_Sharks_Present	How many sharks (incl. guest) were on the panel that episode
Multiple Entrepreneurs	Whether more than one founder pitched (0/1)
US Viewership, Season/Episode/Pitch Number	Show/episode metadata
Pitchers Gender, Pitchers Average Age, Pitchers State	Founder demographics (label-encoded)
<Shark Name> Present (×6)	Individual shark panel-presence flags

Explicitly excluded (post-deal outcome columns — would leak the target): Total Deal Amount, Total Deal Equity, Deal Valuation, Number of Sharks in Deal, every per-shark Investment Amount/Investment Equity column, Loan, Royalty Deal, Advisory Shares Equity, Deal Has Conditions, Guest Investment Amount/Equity.

🤖 ML Models

Four models are trained and compared on an 80/20 train-test split:

Logistic Regression — simple, interpretable baseline
Decision Tree
Random Forest
XGBoost (falls back to GradientBoostingClassifier automatically if XGBoost isn't installed)

Each model is evaluated on:

Accuracy
Precision
Recall
F1-Score
ROC-AUC
Confusion Matrix

The best model (by F1-Score) is saved to models/best_model.pkl using joblib, along with the fitted StandardScaler and the exact feature column order, so it can be reused for inference on new pitches.

📈 Results

Run on the actual Kaggle CSV (1,481 usable rows after dropping 4 missing-label rows, 80/20 stratified split, leakage-free features only):

Model	Accuracy	Precision	Recall	F1-Score	ROC-AUC
Logistic Regression	0.640	0.651	0.896	0.754	0.618
Random Forest	0.582	0.626	0.803	0.703	0.556
Gradient Boosting	0.596	0.644	0.770	0.701	0.555
Decision Tree	0.582	0.658	0.672	0.665	0.564

Best model: Logistic Regression (highest F1 and ROC-AUC). It leans heavily toward predicting "deal" (high recall, 0.90) because ~62% of pitches in the dataset get a deal — worth knowing if you extend this project, since it means the model is only modestly better than the majority-class baseline on the "no deal" class specifically (recall on "Not Successful" is a weak 0.23).

Top 5 factors influencing deal success (from Random Forest feature importance, since Logistic Regression doesn't expose feature_importances_ — see Section 10 of the notebook):

Pitch Number — where in the episode the pitch airs
US Viewership — episode viewership (proxy for season/era effects)
Asking_Valuation — the valuation the founder proposed
Requested_Investment_Amount — how much money was asked for
Episode Number — which episode of the season it aired in

Logistic Regression's coefficients tell a similar but signed story: higher Asking_Valuation and higher Equity_Offered are both associated with a lower chance of getting a deal, while pitching with Multiple Entrepreneurs is associated with a higher chance.

Honest takeaway: ~64% accuracy / 0.62 ROC-AUC is a modest, believable result — not a red flag, given the features are pitch-time-only. It suggests deal outcomes on Shark Tank are driven a lot by things this tabular dataset can't capture (actual pitch delivery, product demo, shark mood/negotiation, on-the-spot chemistry), which is a genuinely interesting and interview-worthy finding in itself.

🚀 Future Improvements
Add NLP-based features from the pitch/business description (e.g. sentiment, keyword extraction) instead of dropping text columns entirely.
Hyperparameter tuning with GridSearchCV / RandomizedSearchCV or Optuna.
Handle class imbalance explicitly with class_weight='balanced' or SMOTE.
Add SHAP values for per-prediction explainability instead of only global feature importance.
Build a small Streamlit/Gradio app so anyone can input pitch details and get a live prediction.
Cross-validation (k-fold) instead of a single train/test split, for more robust metrics.
📁 Project Structure
SharkTankSuccessPrediction/
│
├── data/
│   └── shark_tank_us.csv          # Kaggle dataset (not included — download separately)
│
├── notebook/
│   └── SharkTankPrediction.ipynb  # Full end-to-end analysis
│
├── models/
│   └── best_model.pkl             # Saved best-performing model (+ scaler, feature list)
│
├── requirements.txt
└── README.md
▶️ How to Run
bash
# 1. Clone the repo
git clone https://github.com/<your-username>/SharkTankSuccessPrediction.git
cd SharkTankSuccessPrediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Make sure the dataset is at data/shark_tank_us.csv
#    (download the Kaggle "Shark Tank US Dataset" if you don't already have it)

# 5. Launch Jupyter and run the notebook
jupyter notebook notebook/SharkTankPrediction.ipynb
🧰 Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn · joblib
