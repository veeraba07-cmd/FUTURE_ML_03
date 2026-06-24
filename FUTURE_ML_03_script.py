import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords

# Download NLTK resources
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Setting plot style
sns.set_theme(style="whitegrid")

def clean_resume(resume_text):
    # Remove URLs
    resume_text = re.sub('http\S+\s*', ' ', resume_text)
    # Remove RT and cc
    resume_text = re.sub('RT|cc', ' ', resume_text)
    # Remove hashtags
    resume_text = re.sub('#\S+', ' ', resume_text)
    # Remove mentions
    resume_text = re.sub('@\S+', '  ', resume_text)
    # Remove punctuations
    resume_text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', resume_text)
    # Remove non-ascii characters
    resume_text = re.sub(r'[^\x00-\x7f]', r' ', resume_text)
    # Remove extra whitespace
    resume_text = re.sub('\s+', ' ', resume_text)
    return resume_text.strip().lower()

def run_resume_screening():
    print("--- Starting Resume Screening System Pipeline ---")

    # 1. Data Loading
    print("Step 1: Loading dataset...")
    df = pd.read_csv('UpdatedResumeDataSet.csv', encoding='utf-8')

    # 2. Data Preprocessing
    print("Step 2: Cleaning resumes...")
    df['cleaned_resume'] = df['Resume'].apply(clean_resume)

    # 3. Exploratory Data Analysis
    print("Step 3: Generating EDA visualizations...")
    
    # Category Distribution
    plt.figure(figsize=(15, 8))
    sns.countplot(data=df, y='Category', palette='coolwarm', order=df['Category'].value_counts().index)
    plt.title('Distribution of Resume Categories', fontsize=18)
    plt.xlabel('Count', fontsize=14)
    plt.ylabel('Category', fontsize=14)
    plt.savefig('resume_category_distribution.png', bbox_inches='tight')
    plt.close()

    # 4. Feature Extraction & Model Training
    print("Step 4: Training Classification Model...")
    
    # Vectorization
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words='english', max_features=2500)
    X = tfidf.fit_transform(df['cleaned_resume'])
    y = df['Category']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Classifier (OneVsRest with KNN is standard for this task)
    clf = OneVsRestClassifier(KNeighborsClassifier())
    clf.fit(X_train, y_train)

    # 5. Evaluation
    print("Step 5: Evaluating model...")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"   - Model Accuracy: {accuracy*100:.2f}%")

    # Confusion Matrix Visualization
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=False, cmap='YlGnBu')
    plt.title('Confusion Matrix - Resume Classification', fontsize=16)
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.savefig('resume_confusion_matrix.png', bbox_inches='tight')
    plt.close()

    # 6. Candidate Ranking Logic (Simulation)
    print("Step 6: Simulating Candidate Ranking for 'Data Science' Job Description...")
    
    # Sample Job Description
    job_description = "We are looking for a Data Scientist with expertise in Python, Machine Learning, and NLP."
    cleaned_jd = clean_resume(job_description)
    
    # Vectorize JD
    jd_vector = tfidf.transform([cleaned_jd])
    
    # Calculate Similarity (Cosine Similarity)
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(jd_vector, X).flatten()
    
    # Get Top 5 Candidates
    top_indices = similarities.argsort()[-5:][::-1]
    top_candidates = df.iloc[top_indices][['Category', 'Resume']]
    top_scores = similarities[top_indices]

    # 7. Save Results
    with open('task_3_results.txt', 'w') as f:
        f.write("TASK 3: RESUME SCREENING SYSTEM RESULTS\n")
        f.write("=======================================\n\n")
        f.write(f"1. Overall Classification Accuracy: {accuracy*100:.2f}%\n\n")
        f.write("2. Sample Ranking (Job: Data Scientist):\n")
        for i, (idx, row) in enumerate(top_candidates.iterrows()):
            f.write(f"   Rank {i+1}: Category: {row['Category']} | Score: {top_scores[i]:.4f}\n")
        f.write("\n3. Detailed Classification Report:\n")
        f.write(report)

    print("--- Task 3 execution complete ---")

if __name__ == "__main__":
    run_resume_screening()
