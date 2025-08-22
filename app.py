import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Initialize stemmer
ps = PorterStemmer()

# Preprocessing function
def transform_text(text):
    text = text.lower()
    
    # Try NLTK tokenization, fallback to simple split if it fails
    try:
        text = nltk.word_tokenize(text)
    except:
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
    except:
        for i in text:
            if i not in string.punctuation:
                y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# Load model and vectorizer
tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# Streamlit UI
st.title("SMS Spam Classifier")

input_sms = st.text_area("Enter the SMS message:")

if st.button("Predict"):
    if input_sms.strip():
        # Preprocess
        transformed_sms = transform_text(input_sms)
        
        # Vectorize
        vector_input = tfidf.transform([transformed_sms])
        
        # Predict
        result = model.predict(vector_input)[0]
        
        # Display result
        if result == 1:
            st.error("Spam")
        else:
            st.success("Not Spam")
    else:
        st.warning("Please enter a message to classify.")
