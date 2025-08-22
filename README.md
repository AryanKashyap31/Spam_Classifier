# 📱 SMS Spam Classifier

A machine learning-based SMS spam detection application built with Streamlit, NLTK, and Scikit-learn.

## 🚀 Features

- **Real-time SMS Classification**: Instantly classify SMS messages as spam or legitimate
- **High Accuracy**: Achieves 97%+ accuracy using Multinomial Naive Bayes
- **Beautiful UI**: Modern, responsive interface built with Streamlit
- **Model Retraining**: Ability to retrain the model directly from the app
- **Confidence Scores**: Shows prediction confidence and probabilities
- **Text Preprocessing**: Advanced NLP preprocessing including stemming and stopword removal

## 🛠️ Installation

### Local Development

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

### Cloud Deployment (Streamlit Cloud)

1. **Push your code to GitHub**
2. **Connect to Streamlit Cloud** and deploy from your repository
3. **Use the main app.py** for deployment (includes error handling for NLTK issues)
4. **Alternative**: Use `app_simple.py` if you encounter NLTK tokenization issues

**Deployment Files Included:**
- `packages.txt` - System dependencies
- `.streamlit/config.toml` - Streamlit configuration
- `app_simple.py` - Simplified version without NLTK tokenization

## 📊 Model Details

- **Algorithm**: Multinomial Naive Bayes
- **Vectorization**: TF-IDF with 3,000 features
- **Dataset**: 5,572 SMS messages (spam/ham)
- **Performance**: 
  - Accuracy: ~97%
  - Precision: ~100%

## 🔧 How It Works

1. **Text Preprocessing**: 
   - Convert to lowercase
   - Remove special characters and punctuation
   - Remove stopwords
   - Apply stemming (Porter Stemmer)

2. **Feature Extraction**: 
   - TF-IDF vectorization
   - 3,000 most frequent features

3. **Classification**: 
   - Multinomial Naive Bayes classifier
   - Returns spam/ham prediction with confidence

## 📁 Project Structure

```
sms-spam-classifier-main/
├── app.py              # Main Streamlit application
├── model.pkl           # Trained model (auto-generated)
├── vectorizer.pkl      # TF-IDF vectorizer (auto-generated)
├── spam.csv            # Training dataset
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## 🎯 Usage

1. Enter or paste an SMS message in the text area
2. Click "🔍 Predict" to classify the message
3. View the results with confidence scores
4. Optionally retrain the model using the sidebar

## 🔄 Model Retraining

The app includes a "Retrain Model" button in the sidebar that allows you to:
- Retrain the model with the current dataset
- Update model performance metrics
- Ensure optimal performance

## 📈 Performance Metrics

The sidebar displays real-time model performance:
- **Accuracy**: Overall prediction accuracy
- **Precision**: Precision for spam detection

## 🤝 Contributing

Feel free to contribute by:
- Reporting bugs
- Suggesting new features
- Improving the UI/UX
- Enhancing the model performance

## 🔧 Troubleshooting

### Common Deployment Issues

**NLTK LookupError on Streamlit Cloud:**
- The main `app.py` includes fallback mechanisms for NLTK data issues
- If you still encounter problems, use `app_simple.py` which avoids NLTK tokenization
- Ensure all files (`model.pkl`, `vectorizer.pkl`, `spam.csv`) are in the repository

**Model Loading Errors:**
- Check that `model.pkl` and `vectorizer.pkl` files are present
- Ensure pickle files were created with compatible scikit-learn versions
- Try retraining the model locally and re-uploading the pickle files

**Performance Issues:**
- The app uses Streamlit caching for better performance
- NLTK data downloads are cached to avoid repeated downloads
- Model loading is cached to improve response times

## 📄 License

This project is open source and available under the MIT License.

---

**Built with ❤️ using Streamlit, NLTK, and Scikit-learn**
