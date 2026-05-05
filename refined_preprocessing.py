
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure necessary NLTK data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def preprocess_dataset(file_path):
    print(f"Loading dataset from {file_path}...")
    # Load dataset
    df = pd.read_csv(file_path)
    
    # Drop index column if it exists (usually unnamed)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # Keep only required columns
    print("Columns found:", df.columns.tolist())
    # Ensure columns exist
    required_cols = ['title', 'text', 'target']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        return None

    df = df[required_cols]

    # Combine title and text
    print("Combining title and text...")
    df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')

    # Initialize lemmatizer and stopwords
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        if not isinstance(text, str):
            return ""
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
        # Remove user @ references and '#' 
        text = re.sub(r'\@\w+|\#','', text)
        # Remove non-alphabetic characters
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        
        # Tokenize
        tokens = text.split()
        
        # Remove stopwords and Lemmatize
        # Filtering words with length > 2 to remove noise
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
        
        return " ".join(tokens)

    # Apply cleaning
    print("Cleaning text (this may take a moment)...")
    df['clean_text'] = df['content'].apply(clean_text)

    # Remove empty rows or very short text
    initial_count = len(df)
    df = df[df['clean_text'].str.len() > 10]
    final_count = len(df)
    print(f"Removed {initial_count - final_count} rows with insufficient text.")

    return df

if __name__ == "__main__":
    file_path = r"D:\major project\my work\mental_health.csv"
    df = preprocess_dataset(file_path)
    
    if df is not None:
        print("Dataset size after cleaning:", df.shape)
        print("First 5 rows of clean_text:")
        print(df[['clean_text', 'target']].head())
        
        # Save data
        output_path = r"D:\major project\my work\mental_health_cleaned.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved cleaned data to {output_path}")
