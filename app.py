import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download required NLTK data with error handling
@st.cache_resource
def download_nltk_data():
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        return True
    except Exception as e:
        st.error(f"Error downloading NLTK data: {e}")
        return False

# Download NLTK data
download_nltk_data()

# Initialize stemmer
ps = PorterStemmer()

# Preprocessing function with fallback tokenization
def transform_text(text):
    text = text.lower()
    
    # Try NLTK tokenization, fallback to simple split if it fails
    try:
        text = nltk.word_tokenize(text)
    except LookupError:
        # Fallback: simple word splitting
        text = text.split()
    except Exception as e:
        st.error(f"Tokenization error: {e}")
        text = text.split()

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    try:
        stop_words = set(stopwords.words('english'))
        for i in text:
            if i not in stop_words and i not in string.punctuation:
                y.append(i)
    except LookupError:
        # Fallback: just remove punctuation
        for i in text:
            if i not in string.punctuation:
                y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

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
st.title("📱 SMS Spam Classifier")

input_sms = st.text_area("Enter the SMS message:")

if st.button("Predict"):
    if input_sms.strip():
        try:
            # 1. Preprocess
            transformed_sms = transform_text(input_sms)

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
