import pandas as pd
import re
from sentence_transformers import SentenceTransformer

def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_data():
    df = pd.read_csv("data/e_governance_complain.csv")

    df = df.dropna(subset=["complaint_text"])

    df["clean_text"] = df["complaint_text"].apply(clean_text)

    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    X = encoder.encode(df["clean_text"].tolist(), show_progress_bar=True)

    return df, X, encoder
