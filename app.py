import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.corpus import stopwords

# Download stopwords once
nltk.download('stopwords')

@st.cache_data
def load_data():
    df = pd.read_csv("SMSSpamCollection", sep='\t', header=None, names=['label', 'message'])
    df['label_num'] = df.label.map({'ham': 0, 'spam': 1})
    return df

df = load_data()

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    words = [w for w in text.split() if w.isalpha() and w not in stop_words]
    return ' '.join(words)

df['message_clean'] = df['message'].apply(preprocess_text)
df['msg_len'] = df['message'].apply(len)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df['message_clean'], df['label_num'], test_size=0.2, random_state=42, stratify=df['label_num'])

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

@st.cache_resource
def train_model(_X_train, _y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(_X_train, _y_train)
    return model

model = train_model(X_train, y_train)
accuracy = model.score(X_test, y_test)

st.title("📱 SMS Spam Detection Web App")
st.sidebar.header("Enter SMS Text for Spam Detection")
user_input = st.sidebar.text_area("Type your message here:")

st.sidebar.markdown(f"### Model Accuracy: {accuracy * 100:.2f}%")
st.sidebar.progress(accuracy)

label_counts = df['label'].value_counts()
fig1, ax1 = plt.subplots()
ax1.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', startangle=90, colors=['#8BC34A', '#FF7043'])
ax1.set_title("Spam vs Ham Distribution")
st.pyplot(fig1)

fig2, ax2 = plt.subplots()
sns.histplot(data=df, x='msg_len', hue='label', bins=30, ax=ax2, palette=['#4CAF50', '#FF5722'], alpha=0.6)
ax2.set_title("Message Length Distribution by Label")
ax2.set_xlabel("Message Length (characters)")
st.pyplot(fig2)

def show_wordcloud(label):
    text = " ".join(df[df['label'] == label]['message_clean'])
    wc = WordCloud(width=400, height=300, background_color='white').generate(text)
    plt.figure(figsize=(8, 6))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Word Cloud for {label.title()} Messages")
    st.pyplot(plt)

st.header("Word Clouds")
col1, col2 = st.columns(2)
with col1:
    show_wordcloud('ham')
with col2:
    show_wordcloud('spam')

if st.sidebar.button("Predict"):
    if not user_input.strip():
        st.sidebar.error("Please enter a message.")
    else:
        input_clean = preprocess_text(user_input)
        input_vect = vectorizer.transform([input_clean])
        prediction = model.predict(input_vect)[0]
        if prediction == 1:
            st.error("🚫 This message is predicted as SPAM")
        else:
            st.success("✅ This message is predicted as HAM")
