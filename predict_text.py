import argparse, joblib

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/text_model.joblib")
    ap.add_argument("--text", required=True, help="Text to classify")
    args = ap.parse_args()

    pipe = joblib.load(args.model)
    pred = pipe.predict([args.text])[0]
    proba = getattr(pipe, "predict_proba", lambda x: None)([args.text])
    print("Prediction:", pred)
    if proba is not None:
        print("Class probabilities:", proba[0])

if __name__ == "__main__":
    main()
