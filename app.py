import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime, timedelta
import re
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

# ========== DOWNLOAD NLTK DATA ==========
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    try:
        nltk.data.find('sentiment/vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)

download_nltk_data()

# ========== PREPROCESSOR ==========
class Preprocessor:
    def __init__(self):
        self.pidgin = {
            "wahala": {"english": "trouble", "score": -0.6},
            "yeye": {"english": "foolish", "score": -0.8},
            "sabi": {"english": "know", "score": 0.0},
            "abeg": {"english": "please", "score": 0.0},
            "chop": {"english": "eat", "score": -0.5},
            "obidient": {"english": "obi_supporter", "score": 0.7},
            "jagaban": {"english": "tinubu", "score": 0.3},
            "gbas": {"english": "force", "score": 0.5},
            "shakara": {"english": "show_off", "score": -0.4},
            "comot": {"english": "leave", "score": -0.2},
            "mumu": {"english": "fool", "score": -0.7},
            "no shaking": {"english": "no_problem", "score": 0.2},
            "e get why": {"english": "there_is_reason", "score": -0.3}
        }
        self.stop_words = set(stopwords.words('english')).union({"rt", "amp"})
    
    def preprocess(self, raw_text):
        if not isinstance(raw_text, str):
            return ""
        text = re.sub(r'http\S+', '', raw_text)
        text = re.sub(r'@\w+', '', text)
        text = text.lower()
        words = text.split()
        for i, word in enumerate(words):
            if word in self.pidgin:
                words[i] = self.pidgin[word]['english']
        text = ' '.join(words)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback: simple split if tokenizer fails
            tokens = text.split()
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        return ' '.join(tokens)

# ========== CLASSIFIER ==========
class EnhancedVADER:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.analyzer.lexicon.update({
            "wahala": -0.6, "yeye": -0.8, "sabi": 0.0, "abeg": 0.0,
            "chop": -0.5, "obidient": 0.7, "jagaban": 0.3, "gbas": 0.5,
            "shakara": -0.4, "comot": -0.2, "mumu": -0.7, "no shaking": 0.2,
            "e get why": -0.3
        })
    
    def classify(self, text):
        if not isinstance(text, str) or text.strip() == "":
            return "Neutral"
        scores = self.analyzer.polarity_scores(text)
        compound = scores['compound']
        if compound >= 0.05:
            return "Positive"
        elif compound <= -0.05:
            return "Negative"
        else:
            return "Neutral"

# ========== LOAD SAMPLE DATA ==========
@st.cache_data
def load_data():
    data = {
        "text": [
            "APC has failed the youth. Very disappointing.",
            "I voted for Obi! So excited for change.",
            "INEC announced results. Waiting for final tally.",
            "This yeye government is wahala o.",
            "Jagaban is the only one who can fix the economy.",
            "Obidients are taking over! No shaking.",
            "The election was free and fair.",
            "I don't trust any politician anymore.",
            "Tinubu is the best candidate for Nigeria.",
            "Atiku will bring prosperity to this country.",
            "Peter Obi is the hope of the youth.",
            "APC is corrupt and incompetent.",
            "PDP has failed Nigeria for 16 years.",
            "I am voting for Labour Party this year.",
            "The electoral process needs urgent reform.",
            "INEC must ensure transparent collation of results.",
            "Security concerns are affecting voting in some areas.",
            "The economy is the biggest issue this election.",
            "Youths are demanding change from the old order.",
            "This election will determine Nigeria's future.",
            "I love Atiku's economic plan, it makes sense.",
            "Obi is too inexperienced to lead a country.",
            "Tinubu is a master strategist and visionary.",
            "The candidates debated well on national television.",
            "Election day was peaceful in most parts of the country.",
            "There are reports of vote buying in some states.",
            "The youth vote will be decisive this election.",
            "I am proud to be a Nigerian voter.",
            "We need leaders who will unite this country.",
            "The future of Nigeria is bright with the right leadership."
        ]
    }
    df = pd.DataFrame(data)
    base_date = datetime(2023, 2, 25)
    df['created_at'] = [base_date + timedelta(days=i % 7) for i in range(len(df))]
    return df

# ========== MAIN DASHBOARD ==========
st.set_page_config(page_title="Nigeria Election Sentiment Monitor", layout="wide")
st.title("🗳️ Nigeria Election Sentiment Analysis System")
st.markdown("### *Demonstration Version – Sample Tweets from 2023 Nigerian Election*")

# Load and process data
df = load_data()

# Preprocess and classify
pre = Preprocessor()
clf = EnhancedVADER()

df['cleaned'] = df['text'].apply(pre.preprocess)
df['sentiment'] = df['cleaned'].apply(clf.classify)

# ========== METRICS ==========
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Tweets", len(df))
pos_pct = len(df[df['sentiment']=='Positive'])/len(df)*100
neg_pct = len(df[df['sentiment']=='Negative'])/len(df)*100
neu_pct = len(df[df['sentiment']=='Neutral'])/len(df)*100
col2.metric("Positive", f"{pos_pct:.1f}%")
col3.metric("Negative", f"{neg_pct:.1f}%")
col4.metric("Neutral", f"{neu_pct:.1f}%")

# ========== VISUALISATIONS ==========
col_left, col_right = st.columns(2)

with col_left:
    pie_data = df['sentiment'].value_counts().reset_index()
    pie_data.columns = ['sentiment', 'count']
    fig1 = px.pie(pie_data, values='count', names='sentiment', 
                  title="Overall Sentiment Distribution",
                  color='sentiment',
                  color_discrete_map={'Positive':'green', 'Negative':'red', 'Neutral':'blue'})
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    bar_data = df['sentiment'].value_counts().reset_index()
    bar_data.columns = ['sentiment', 'count']
    fig2 = px.bar(bar_data, x='sentiment', y='count', 
                  title="Sentiment Counts",
                  color='sentiment',
                  color_discrete_map={'Positive':'green', 'Negative':'red', 'Neutral':'blue'})
    st.plotly_chart(fig2, use_container_width=True)

# ========== TIME SERIES ==========
df['date'] = pd.to_datetime(df['created_at']).dt.date
time_series = df.groupby(['date', 'sentiment']).size().reset_index(name='count')
fig3 = px.line(time_series, x='date', y='count', color='sentiment',
               title="Sentiment Trend Over Time (Simulated)",
               color_discrete_map={'Positive':'green', 'Negative':'red', 'Neutral':'blue'})
st.plotly_chart(fig3, use_container_width=True)

# ========== SAMPLE TWEETS ==========
st.subheader("📝 Sample Tweets with Sentiment")
st.dataframe(df[['text', 'sentiment']], use_container_width=True)

# ========== SENTIMENT ANALYSER TOOL ==========
st.markdown("---")
st.subheader("🔍 Live Sentiment Analyser")
st.write("Enter any Nigerian election-related tweet to see its sentiment:")

user_input = st.text_input("Type a tweet here:", "Jagaban will fix Nigeria!")
if user_input:
    cleaned = pre.preprocess(user_input)
    sentiment = clf.classify(cleaned)
    
    if sentiment == "Positive":
        st.success(f"✅ Sentiment: {sentiment}")
    elif sentiment == "Negative":
        st.error(f"❌ Sentiment: {sentiment}")
    else:
        st.info(f"➖ Sentiment: {sentiment}")
    
    st.caption(f"Cleaned text: {cleaned}")

st.markdown("---")
st.caption("Developed for BSc Thesis: Social Media Sentiment Analysis for Nigerian Elections")
