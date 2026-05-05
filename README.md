# Mental Health Classification using BERT and XAI

**[GitHub Repository Link](<https://github.com/yashgupta110/mental-health-major-project>)**

This project implements a comprehensive machine learning pipeline for classifying mental health conditions (Stress, Depression, Bipolar, Personality, Anxiety) using a fine-tuned BERT model, compared against traditional machine learning models (Random Forest). It also incorporates Explainable AI (XAI) techniques to provide transparency and interpretability to the model's predictions.

## Software and Libraries Used

To run this project, you need the following software and libraries:

**Programming Language:**
- Python 3.8+

**Core Data Science & Machine Learning:**
- `pandas`: Data manipulation and analysis
- `numpy`: Numerical computing
- `scikit-learn`: Traditional machine learning (Random Forest, TF-IDF, evaluation metrics)

**Deep Learning & NLP:**
- `torch` (PyTorch): Deep learning framework
- `transformers` (Hugging Face): Pre-trained BERT model and tokenizer
- `nltk`: Natural language processing (Stopwords, Lemmatization, Tokenization)

**Visualization & XAI:**
- `matplotlib`: Data visualization
- `seaborn`: Statistical data visualization (e.g., Confusion Matrices)
- `wordcloud`: Generating word clouds for feature visualization

## Key Project Files

- `refined_preprocessing.py`: Cleans and prepares raw text data for modeling.
- `notebooks/baseline.ipynb`: Exploratory Data Analysis (EDA) and baseline model setup.
- `kaggle_bert_training.ipynb`: Fine-tunes the BERT model for mental health classification.
- `test_bert_model.py`: Tests the local setup of the trained BERT model.
- `xai_analysis.py`: Evaluates and analyzes the models using Explainable AI techniques, generating visual results.

## Execution Instructions

Follow these steps sequentially to run the complete pipeline on your local machine or cloud environment:

### Step 1: Environment Setup
1. Clone the repository and navigate to the project directory.
2. Install the required Python libraries using `pip`:
   ```bash
   pip install pandas numpy scikit-learn torch transformers nltk matplotlib seaborn wordcloud
   ```

### Step 2: Data Preprocessing
Run the preprocessing script to clean the raw dataset (`mental_health.csv`). This script will remove noise, apply lemmatization, and generate a cleaned dataset (`mental_health_cleaned.csv`).
```bash
python refined_preprocessing.py
```

### Step 3: Baseline Analysis and EDA
Open and run the baseline notebook to explore the dataset's distribution, clean up data anomalies, and establish baseline performance metrics.
```bash
jupyter notebook notebooks/baseline.ipynb
```

### Step 4: Train the BERT Model
Execute `kaggle_bert_training.ipynb` (ideally in a GPU environment such as Kaggle, Google Colab, or a local machine with CUDA) to fine-tune the BERT model. 
- Ensure that the trained model and tokenizers are saved to the `bert/` directory within your project folder once training is complete.

### Step 5: Test the Trained Model
Verify that the BERT model was successfully saved and is functioning correctly by evaluating it on sample text.
```bash
python test_bert_model.py
```

### Step 6: Explainable AI (XAI) Analysis
Run the XAI analysis script to compare the BERT model's performance against the Random Forest baseline and to generate visual explanations of the model's behavior.
```bash
python xai_analysis.py
```
*Note: This script will output several visualizations (e.g., `rf_feature_importance.png`, `confusion_matrices.png`, `model_comparison.png`, `wordclouds_per_class.png`) and a detailed text summary (`xai_analysis_results.txt`) directly in your project directory.*
