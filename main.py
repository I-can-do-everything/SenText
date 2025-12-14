import spacy
import nltk
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import sent_tokenize
import numpy as np
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

# --------------------------
# Setup
# --------------------------
nltk.download("punkt", quiet=True)
nlp = spacy.load("en_core_web_sm")

# --------------------------
# Preloaded Models
# --------------------------
# Emotion Transformer (DistilRoBERTa)
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

# Sentiment Transformer (optional, for fusion)
sentiment_classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


summarizer = pipeline("summarization", model="facebook/bart-large-cnn")


def sentiment_analysis(text):
    blob = TextBlob(text)
    # Transformer sentiment fusion
    trans_result = sentiment_classifier(text)[0]
    trans_polarity = 1.0 if trans_result["label"] == "POSITIVE" else -1.0
    # Weighted fusion
    fused_polarity = round(0.6*blob.sentiment.polarity + 0.4*trans_polarity, 3)
    return {
        "polarity": fused_polarity,
        "subjectivity": round(blob.sentiment.subjectivity, 3)
    }


def emotion_detection(text):
    sentences = sent_tokenize(text)
    all_distributions = []
    for sent in sentences:
        results = emotion_classifier(sent)[0]  # list of dicts
        # Build distribution dict
        dist = {r['label']: r['score'] for r in results}
        all_distributions.append(dist)


    aggregated = {}
    for dist in all_distributions:
        for k, v in dist.items():
            aggregated[k] = aggregated.get(k, 0) + v
    total = sum(aggregated.values())
    aggregated = {k: round(v/total, 3) for k, v in aggregated.items()}

    # Dominant emotion
    dominant = max(aggregated, key=aggregated.get)
    return {
        "emotion": dominant,
        "confidence": aggregated[dominant],
        "distribution": aggregated,
        "sentence_emotions": all_distributions
    }


def text_type_identifier(text):
    text = text.strip()
    if text.endswith("?"):
        return "Question"
    command_verbs = ["do", "make", "write", "create", "stop", "start"]
    if text.split()[0].lower() in command_verbs:
        return "Command"
    narrative_markers = ["once", "then", "after", "suddenly", "eventually"]
    if any(w in text.lower() for w in narrative_markers):
        return "Narrative"
    return "Statement"


def tfidf_summarise(text, n=2):
    sentences = sent_tokenize(text)
    if len(sentences) <= n:
        return text
    vectoriser = TfidfVectorizer()
    tfidf = vectoriser.fit_transform(sentences)
    scores = np.sum(tfidf.toarray(), axis=1)
    ranked = sorted(((score, sent) for score, sent in zip(scores, sentences)), reverse=True)
    top_sentences = [sent for _, sent in ranked[:n]]
    summary_text = " ".join(top_sentences)
    # Optional transformer polish
    try:
        summ = summarizer(summary_text, max_length=50, min_length=20, do_sample=False)
        return summ[0]['summary_text']
    except:
        return summary_text

def named_entities(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


def pos_keywords(text, top_k=10):
    doc = nlp(text)
    # Extract candidate phrases
    candidates = set()
    for chunk in doc.noun_chunks:
        if len(chunk.text.split()) <= 3:
            candidates.add(chunk.text.lower())
    for token in doc:
        if token.pos_ == "VERB" and not token.is_stop:
            candidates.add(token.lemma_.lower())
    candidates = list(candidates)

    # Semantic scoring via embeddings
    sentence_embedding = embedding_model.encode(text, convert_to_tensor=True)
    candidate_embeddings = embedding_model.encode(candidates, convert_to_tensor=True)
    cos_scores = util.cos_sim(candidate_embeddings, sentence_embedding)
    scored_candidates = [(c, float(cos_scores[i])) for i, c in enumerate(candidates)]
    scored_candidates.sort(key=lambda x: x[1], reverse=True)
    return [c for c, s in scored_candidates[:top_k]]


def tone_index(sentiment, emotion_data, entity_count):
    base = 50
    base += sentiment["polarity"] * 30
    base += (1 - sentiment["subjectivity"]) * 10
    base += min(entity_count * 2, 10)

    # Emotion adjustment (weighted by confidence)
    emotion = emotion_data["emotion"]
    confidence = emotion_data["confidence"]
    if emotion in ["anger", "fear", "sadness"]:
        base -= 10 * confidence
    elif emotion in ["joy", "love", "surprise"]:
        base += 10 * confidence

    # Emotion conflict penalty (variance across sentences)
    sentence_emotions = emotion_data.get("sentence_emotions", [])
    if len(sentence_emotions) > 1:
        # calculate variance of dominant emotions
        dom_scores = [max(d.values()) for d in sentence_emotions]
        variance = np.var(dom_scores)
        base -= variance * 10

    return int(max(0, min(100, base)))


def analyse_text(text):
    sentiment = sentiment_analysis(text)
    emotion = emotion_detection(text)
    text_type = text_type_identifier(text)
    summary = tfidf_summarise(text)
    entities = named_entities(text)
    keywords = pos_keywords(text)
    tone = tone_index(sentiment, emotion, len(entities))

    print("\n========== TEXTSENSE PRO ANALYSIS ==========")
    print("Text Type:", text_type)
    print("Emotion:", emotion)
    print("Sentiment:", sentiment)
    print("Tone Index:", tone)
    print("\nSummary:\n", summary)
    print("\nNamed Entities:", entities)
    print("\nKeywords:", keywords)
    print("===========================================\n")

# --------------------------
# Entry Point
# --------------------------
if __name__ == "__main__":
    user_text = input("Enter text to analyze:\n\n")
    analyse_text(user_text)
