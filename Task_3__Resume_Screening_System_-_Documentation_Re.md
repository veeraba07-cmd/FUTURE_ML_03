# Task 3: Resume Screening System - Documentation Report

## 1. Project Overview

The "Resume Screening System" is an AI-powered tool designed to automate the process of filtering and ranking candidate resumes based on job descriptions. In modern recruitment, HR departments receive thousands of resumes, making manual screening impossible. This system uses Natural Language Processing (NLP) to categorize resumes and rank them by relevance, significantly speeding up the hiring process.

## 2. Objectives

*   Build a classification model to automatically categorize resumes into predefined job roles (e.g., Data Science, Java Developer, HR, etc.).
*   Implement a ranking algorithm that calculates the similarity between a job description and a pool of resumes.
*   Visualize the distribution of candidate profiles across different industries.
*   Provide a scalable solution for high-volume recruitment screening.

## 3. Key Features

*   **Advanced Text Cleaning**: Specialized regex-based cleaning to remove URLs, hashtags, mentions, and non-ASCII characters from resumes.
*   **TF-IDF Feature Extraction**: Converts raw resume text into weighted numerical vectors, highlighting unique skills and keywords.
*   **K-Nearest Neighbors (KNN) Classifier**: A robust multi-class classification approach to identify the professional category of a resume.
*   **Cosine Similarity Ranking**: A mathematical approach to rank candidates by comparing their resume vectors against a job description vector.
*   **Automated Insights**: Generates performance reports and visualization charts for HR analytics.

## 4. Technical Stack

*   **Python**: Core logic.
*   **Scikit-learn**: For TF-IDF vectorization, KNN classification, and cosine similarity.
*   **NLTK**: For language processing and stop-word management.
*   **Pandas**: For structured data handling.
*   **Matplotlib & Seaborn**: For recruitment data visualization.

## 5. Model Performance

The model demonstrates exceptional accuracy in professional category classification:

*   **Overall Accuracy**: **97.93%**
*   **Ranking Precision**: Successfully identifies top-ranked candidates with high relevance scores (Cosine Similarity).

## 6. Visualizations

### 6.1 Resume Category Distribution
Shows the volume of candidates available for each job role in the dataset.
![Resume Category Distribution](https://private-us-east-1.manuscdn.com/sessionFile/1EEXwdviKgU6n5Hp8Lp3H4/sandbox/gyu3jVdUhx8KDMPhkGV8bB-images_1782319649569_na1fn_L2hvbWUvdWJ1bnR1L3Jlc3VtZV9jYXRlZ29yeV9kaXN0cmlidXRpb24.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvMUVFWHdkdmlLZ1U2bjVIcDhMcDNINC9zYW5kYm94L2d5dTNqVmRVaHg4S0RNUGhrR1Y4YkItaW1hZ2VzXzE3ODIzMTk2NDk1NjlfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzSmxjM1Z0WlY5allYUmxaMjl5ZVY5a2FYTjBjbWxpZFhScGIyNC5wbmciLCJDb25kaXRpb24iOnsiRGF0ZUxlc3NUaGFuIjp7IkFXUzpFcG9jaFRpbWUiOjE3OTg3NjE2MDB9fX1dfQ__&Key-Pair-Id=K2HSFNDJXOU9YS&Signature=dAge~VrG8v2cvrG5HQ6h7n3Hb9p~zAM5Ie3GUjetREw0AXXJPPxkSQHCiTCwNrdBY1~v6MkhY5r5hfeQMpa0n-2uN0hMcKuuVdhlCxrjKoHMKCLzNwMbWk8BIExcwiP4RIzXiPzwPISQGTFkzIwZxPMChkx9ISSMKhHF~U9NbtelBTOyZ25DZi75H2nkz5FQKEzDPZGa4bGmS45uY128ZwBH5Zd3QrLGzH9yXKVkIeKktQtAHT1s7l5BjRZWkC96wDnfiMirmxV~1aR4jebF0CoXyTRfBTkeGQyqH86iX~pmmka~EcaZzH5Lgv0-pum6ei4g150KvB-S8-scN8FGzg__)

### 6.2 Confusion Matrix
Demonstrates the model's high precision in distinguishing between similar job roles.
![Resume Confusion Matrix](https://private-us-east-1.manuscdn.com/sessionFile/1EEXwdviKgU6n5Hp8Lp3H4/sandbox/gyu3jVdUhx8KDMPhkGV8bB-images_1782319649569_na1fn_L2hvbWUvdWJ1bnR1L3Jlc3VtZV9jb25mdXNpb25fbWF0cml4.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvMUVFWHdkdmlLZ1U2bjVIcDhMcDNINC9zYW5kYm94L2d5dTNqVmRVaHg4S0RNUGhrR1Y4YkItaW1hZ2VzXzE3ODIzMTk2NDk1NjlfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzSmxjM1Z0WlY5amIyNW1kWE5wYjI1ZmJXRjBjbWw0LnBuZyIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc5ODc2MTYwMH19fV19&Key-Pair-Id=K2HSFNDJXOU9YS&Signature=I8cCQ4fS0cY5xVSrlaFebgKXLLH5WLps-yLmSgONNPso8JncGAAu33fdkI8-1GTR~0fvPQQYGDR2TI6M6GZaerPnYjNNGSx3bClXrfiwEUhvRWdzrK~EfNXTRsjvZ0QL-5u3MxVmT8Vn5GDobZ8P2bddyRc9VKH533fbYcbyVAt0eB0uexnjOhSqLISo9-3VOSFkY29lCfSt~UiogPRhEU0ICbcdfPjObxrxRpY8rJqiHkmV4vM49bYY65RXqOKDDmC~9lCAp1~R8538AokJzGCYjD1oo9n8NsbYucs4DthfTAJUoKk7a32bYVLpW4AB1J-PLSTkCuWXLg64UBWHEw__)

## 7. Business Impact & Conclusion

*   **Efficiency**: Reduces the initial screening time from days to seconds.
*   **Objectivity**: Provides a data-driven ranking system that reduces human bias in the first round of screening.
*   **Candidate Matching**: Ensures that only the most relevant candidates (based on skills and experience) are passed to the interview stage.

This system provides a solid foundation for an automated Applicant Tracking System (ATS) that can be further enhanced with deep learning models.
