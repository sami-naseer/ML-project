import os
import pandas as pd
from joblib import dump


def main():
    # =========================
    # STEP 1: LOAD DATA
    # =========================
    input_path = os.path.join("data.set", "data.csv.csv")
    output_path = "processed_medicine_data.csv"

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    df = pd.read_csv(input_path)

    #  print dataset info ---
    print("\n================ DATA LOADED ================")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumns:", df.columns)

    # =========================
    # STEP 2: CLEANING
    # =========================.
    drop_cols = ["Image URL"]
    df = df.drop([c for c in drop_cols if c in df.columns], axis=1)


    df = df.drop_duplicates()

    for col in ["Uses", "Side_effects"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower()

    print("\n================ AFTER CLEANING ================")
    print(df.head())

    # =========================
    # STEP 3: TARGET CREATION
    # =========================
    df["Target"] = df["Poor Review %"].apply(lambda x: 1 if x > 30 else 0)

    print("\n================ TARGET SAMPLE ================")
    print(df[["Poor Review %", "Target"]].head())

    # Here Ikeeped processed_medicine_data.csv saved for future use
    df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned dataset: {output_path}")

    # =========================
    # STEP 4: ML PIPELINE
    # =========================
    print("\n================ ML PIPELINE STARTED ================")

    #  importing ML tools inside main
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    # Text features 
    text_data = (
        df["Composition"].astype(str) + " " +
        df["Uses"].astype(str) + " " +
        df["Side_effects"].astype(str) + " " +
        df["Manufacturer"].astype(str)
    )

    y = df["Target"]

    print("\nSample Text Input:")
    print(text_data.head())

    # Train-test split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        text_data,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTrain size:", len(X_train_text))
    print("Test size:", len(X_test_text))

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)

    print("\nTF-IDF Shape (Train):", X_train.shape)
    print("TF-IDF Shape (Test):", X_test.shape)

    # MODEL
    model = RandomForestClassifier(n_estimators=200, random_state=42)

    print("\nTraining model...")
    model.fit(X_train, y_train)
    print("Model training completed!")

    # =========================
    # PREDICTIONS
    # =========================
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print("\nSample Predictions (Test):")
    print(test_pred[:10])

    
    # ACCURACY
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print("\n================ FINAL RESULTS ================")
    print("Training Accuracy:", train_acc)
    print("Testing Accuracy:", test_acc)

    
    # SAVing MODEL + VECTORIZER
    
    print("\nSaving trained model and TF-IDF vectorizer...")
    dump(model, "model.pkl")
    dump(tfidf, "tfidf.pkl")
    print("Saved: model.pkl and tfidf.pkl")


if __name__ == "__main__":
    main()

