# Resume Screening System (Task 3)

## Project Overview
This project is an AI-powered Resume Screening System that automatically categorizes resumes and ranks them based on their relevance to a specific job description using NLP and Machine Learning.

## Key Features
- **Automated Classification**: Categorizes resumes into 25+ professional roles.
- **Candidate Ranking**: Uses Cosine Similarity to rank candidates against job descriptions.
- **NLP Pipeline**: Includes custom text cleaning, tokenization, and TF-IDF vectorization.
- **High Accuracy**: Achieved a classification accuracy of **97.93%**.

## Tech Stack
- Python
- Scikit-learn (KNN, OneVsRest, Tfidf)
- NLTK
- Pandas, Matplotlib, Seaborn

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn nltk matplotlib seaborn
   ```
2. Run the screening script:
   ```bash
   python FUTURE_ML_03_script.py
   ```

## Results
- **`resume_category_distribution.png`**: Visualizes the candidate pool.
- **`resume_confusion_matrix.png`**: Shows model classification performance.
- **`task_3_results.txt`**: Contains the accuracy report and a sample ranking for a Data Science role.
