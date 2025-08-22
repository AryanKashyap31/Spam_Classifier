import streamlit as st
import pickle
import string
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download required NLTK data with error handling
@st.cache_resource
def download_nltk_data():
    try:
        import nltk
        nltk.download('stopwords', quiet=True)
        return True
    except Exception as e:
        st.error(f"Error downloading NLTK data: {e}")
        return False

# Download NLTK data
download_nltk_data()

# Initialize stemmer
ps = PorterStemmer()

# Simple preprocessing function without NLTK tokenization
def transform_text_simple(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers, keep only letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Split into words
    words = text.split()
    
    # Remove stopwords (with fallback)
    try:
        stop_words = set(stopwords.words('english'))
        words = [word for word in words if word not in stop_words]
    except:
        # Fallback: just keep all words
        pass
    
    # Apply stemming
    words = [ps.stem(word) for word in words]
    
    return " ".join(words)

# Load vectorizer and model with error handling
@st.cache_resource
def load_model():
    try:
        tfidf = pickle.load(open("vectorizer.pkl", "rb"))
        model = pickle.load(open("model.pkl", "rb"))
        return tfidf, model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

# Load the model
tfidf, model = load_model()

# Check if model loaded successfully
if tfidf is None or model is None:
    st.error("Failed to load the model. Please check if model.pkl and vectorizer.pkl files are present.")
    st.stop()

# Streamlit UI
st.title("📱 SMS Spam Classifier (Simple Version)")

input_sms = st.text_area("Enter the SMS message:")

if st.button("Predict"):
    if input_sms.strip():
        try:
            # 1. Preprocess
            transformed_sms = transform_text_simple(input_sms)

            # 2. Vectorize
            vector_input = tfidf.transform([transformed_sms])

            # 3. Predict
            result = model.predict(vector_input)[0]

            # 4. Display
            if result == 1:
                st.error("🚨 Spam")
            else:
                st.success("✅ Not Spam")
                
            # Show processed text for debugging
            with st.expander("Show processed text"):
                st.code(transformed_sms)
                
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.info("Please try again with a different message.")
    else:
        st.warning("⚠️ Please enter a message to classify.")

# Add information about the simple version
st.markdown("---")
st.info("""
**Note:** This is a simplified version that avoids NLTK tokenization issues in cloud deployments.
It uses basic text preprocessing but should still provide good spam detection results.
""")
