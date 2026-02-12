import streamlit as st
import pandas as pd
import re

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    st.error("scikit-learn is not installed. Please install it using 'pip install scikit-learn'")

try:
    import nltk
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    st.error("NLTK is not installed. Please install it using 'pip install nltk'")

def read_csv_with_encoding(uploaded_file):
    """
    Try different encodings to read the CSV file
    """
    encodings = ['utf-8', 'iso-8859-1', 'cp1252', 'latin1']
    
    for encoding in encodings:
        try:
            return pd.read_csv(uploaded_file, encoding=encoding, delimiter=';')
        except UnicodeDecodeError:
            continue
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            return None
    
    st.error("Could not read the file with any of the common encodings. Please ensure the file is properly formatted.")
    return None

def preprocess_text(text):
    """
    Preprocess text by converting to lowercase and removing special characters
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers, but keep German umlauts
    text = re.sub(r'[^a-záäéíóúýßüöä\s]', '', text)
    
    return text

def calculate_similarity(job_desc, resume_text):
    """
    Calculate similarity between job description and resume using basic text comparison
    """
    if not SKLEARN_AVAILABLE:
        st.warning("Similarity calculation requires scikit-learn")
        return 0
    
    # Preprocess texts
    processed_job_desc = preprocess_text(job_desc)
    processed_resume = preprocess_text(resume_text)
    
    try:
        # Create TF-IDF Vectorizer
        vectorizer = TfidfVectorizer()
        
        # Combine texts for vectorization
        tfidf_matrix = vectorizer.fit_transform([processed_job_desc, processed_resume])
        
        # Calculate cosine similarity
        cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        
        return cosine_sim
    except Exception as e:
        st.error(f"Error calculating similarity: {str(e)}")
        return 0

def keyword_match_score(job_desc, resume_text):
    """
    Calculate keyword match score with support for German characters
    """
    if NLTK_AVAILABLE:
        stop_words = set(stopwords.words('english'))
    else:
        stop_words = {'der', 'die', 'das', 'und', 'oder', 'aber', 'in', 'im', 'an', 'auf', 'für', 'von', 'mit'}
    
    # Preprocess and split into words
    job_keywords = set(word for word in preprocess_text(job_desc).split() if word not in stop_words)
    resume_keywords = set(word for word in preprocess_text(resume_text).split() if word not in stop_words)
    
    matching_keywords = job_keywords.intersection(resume_keywords)
    
    # Calculate keyword match percentage
    keyword_match_percentage = len(matching_keywords) / len(job_keywords) * 100 if job_keywords else 0
    
    return keyword_match_percentage

def rank_applications(df, job_description):
    """
    Rank job applications based on job description
    """
    if not SKLEARN_AVAILABLE:
        st.warning("Advanced ranking requires scikit-learn. Using basic keyword matching only.")
        df['total_score'] = df['resume_text'].apply(lambda x: keyword_match_score(job_description, x))
        return df.sort_values('total_score', ascending=False)
    
    # Calculate similarity and keyword scores
    df['similarity_score'] = df['resume_text'].apply(lambda x: calculate_similarity(job_description, x))
    df['keyword_score'] = df['resume_text'].apply(lambda x: keyword_match_score(job_description, x))
    
    # Combine scores with weighted average
    df['total_score'] = (0.7 * df['similarity_score'] * 100) + (0.3 * df['keyword_score'])
    
    # Sort by total score in descending order
    return df.sort_values('total_score', ascending=False)

def main():
    st.title('Job Application Ranking Tool')
    
    # Library availability warnings
    if not SKLEARN_AVAILABLE:
        st.warning("⚠️ scikit-learn is not installed. Basic functionality will be limited.")
    
    if not NLTK_AVAILABLE:
        st.warning("⚠️ NLTK is not installed. Basic text processing will be used.")
    
    # Sidebar for job description input
    st.sidebar.header('Job Description')
    job_description = st.sidebar.text_area('Paste Job Description Here')
    
    # File uploader for CSV with job applications
    uploaded_file = st.file_uploader("Upload CSV with Job Applications", type=['csv'])
    
    if uploaded_file is not None:
        # Read the uploaded CSV with proper encoding
        df = read_csv_with_encoding(uploaded_file)
        
        if df is not None:
            # Check required columns
            required_columns = ['name', 'resume_text']
            if not all(col in df.columns for col in required_columns):
                st.error(f"CSV muss folgende Spalten enthalten: {required_columns}")
                return
            
            # Ranking button
            if st.button('Bewerbungen bewerten'):
                if job_description:
                    # Show processing message
                    with st.spinner('Bewertung läuft...'):
                        # Rank applications
                        ranked_df = rank_applications(df, job_description)
                        
                        # Display results
                        st.subheader('Bewertete Bewerbungen')
                        for index, row in ranked_df.iterrows():
                            st.write(f"**{row['name']}** - Übereinstimmung: {row['total_score']:.2f}%")
                        
                        # Optional: Download ranked results
                        st.download_button(
                            label="Ergebnisse herunterladen",
                            data=ranked_df.to_csv(index=False),
                            file_name='bewertete_bewerbungen.csv',
                            mime='text/csv'
                        )
                else:
                    st.warning('Bitte geben Sie eine Stellenbeschreibung ein')

if __name__ == '__main__':
    main()