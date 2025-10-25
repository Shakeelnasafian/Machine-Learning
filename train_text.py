import argparse, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with columns: text,label")
    ap.add_argument("--model_out", default="artifacts/text_model.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X, y = df["text"].astype(str), df["label"].astype(str)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=50000)),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1))
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)

    print(f"Accuracy: {accuracy_score(y_val, preds):.4f}")
    print(classification_report(y_val, preds, digits=4))

    joblib.dump(pipe, args.model_out)
    print(f"Saved model -> {args.model_out}")

if __name__ == "__main__":
    main()
