# SMS Spam Classifier

A simple machine learning-based SMS spam detection application built with Streamlit, NLTK, and Scikit-learn.

## Features

- **SMS Classification**: Instantly classify SMS messages as spam or legitimate
- **High Accuracy**: Achieves 97%+ accuracy using Multinomial Naive Bayes
- **Simple Interface**: Clean and straightforward user interface

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd sms-spam-classifier-main
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** and navigate to `http://localhost:8501`

## Usage

1. Enter or paste an SMS message in the text area
2. Click "Predict" to classify the message
3. View the result: "Spam" or "Not Spam"

## Model Details

- **Algorithm**: Multinomial Naive Bayes
- **Vectorization**: TF-IDF with 3,000 features
- **Dataset**: 5,572 SMS messages (spam/ham)
- **Performance**: ~97% accuracy

## How It Works

1. **Text Preprocessing**: Converts text to lowercase, removes special characters and stopwords
2. **Stemming**: Reduces words to their root form
3. **Vectorization**: Converts text to numerical features using TF-IDF
4. **Classification**: Uses Multinomial Naive Bayes to predict spam/ham

## Project Structure

```
sms-spam-classifier-main/
├── app.py              # Main Streamlit application
├── model.pkl           # Trained model
├── vectorizer.pkl      # TF-IDF vectorizer
├── spam.csv            # Training dataset
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Built with

- Streamlit
- NLTK
- Scikit-learn
- Python
