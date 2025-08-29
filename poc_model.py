import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import spacy

# Load the small manual dataset
try:
    df = pd.read_csv('disaster_data.csv')
except FileNotFoundError:
    print("Error: 'disaster_data.csv' not found. Please create it first.")
    exit()

print("--- Initial Data ---")
print(df.head())
print("\nClass Distribution:")
print(df['disaster_type'].value_counts())

# 1. DATA PREPROCESSING
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove URLs, mentions, and hashtags
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Tokenize
    tokens = text.split()
    # Remove stopwords and lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['processed_text'] = df['text'].apply(preprocess_text)

print("\n--- Processed Data ---")
print(df[['text', 'processed_text']].head())

# 2. FEATURE EXTRACTION (TF-IDF)
X = df['processed_text']
y = df['disaster_type'] # Our target variable

vectorizer = TfidfVectorizer(max_features=1000)
X_tfidf = vectorizer.fit_transform(X)

# 3. MODEL TRAINING AND EVALUATION (for Disaster Type)
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.5, random_state=42, stratify=y)

# We'll start with a simple, reliable model: Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print("\n--- Model Evaluation (Disaster Type Classification) ---")
print(classification_report(y_test, y_pred))

# 4. INFORMATION EXTRACTION (NER with SpaCy)
print("\n--- Information Extraction (NER) Demo ---")
nlp = spacy.load("en_core_web_sm")

# Let's test NER on some sample sentences from our data
sample_texts = [
    "Flash floods reported in downtown Houston after heavy rainfall.",
    "Help! We are trapped on our roof at 123 Oak Street due to rising floodwaters.",
    "Breaking: Massive 7.2 magnitude earthquake hits central Mexico."
]

for text in sample_texts:
    print(f"\nOriginal Text: '{text}'")
    doc = nlp(text)
    print("Entities Found:")
    if not doc.ents:
        print("  - No named entities found by SpaCy.")
    for ent in doc.ents:
        # GPE: Geopolitical Entity (countries, cities, states)
        # LOC: Location (non-GPE locations, mountain ranges, bodies of water)
        # ORG: Organization
        # CARDINAL: Numbers
        print(f"  - Entity: '{ent.text}', Label: '{ent.label_}'")

# 5. PREDICT ON NEW, UNSEEN DATA
print("\n--- Testing on a new sentence ---")
new_sentence = "There is a huge fire near the Golden Gate Bridge in San Francisco!"
processed_sentence = preprocess_text(new_sentence)
vectorized_sentence = vectorizer.transform([processed_sentence])

prediction = model.predict(vectorized_sentence)
print(f"The model predicts '{new_sentence}' as: {prediction[0]}")

# Let's see what NER finds in the new sentence
doc_new = nlp(new_sentence)
print("Entities Found:")
for ent in doc_new.ents:
    print(f"  - Entity: '{ent.text}', Label: '{ent.label_}'")