import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def load_training_rows(data_path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []

    with data_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])

    return texts, labels


def train_and_save(data_path: Path, model_path: Path) -> Pipeline:
    texts, labels = load_training_rows(data_path)
    model = Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


def load_or_train_model(data_path: Path, model_path: Path) -> Pipeline:
    if model_path.exists():
        return joblib.load(model_path)
    return train_and_save(data_path, model_path)


def predict_with_explanation(model: Pipeline, text: str) -> dict[str, object]:
    probabilities = model.predict_proba([text])[0]
    labels = list(model.classes_)
    best_index = int(probabilities.argmax())
    label = labels[best_index]
    confidence = round(float(probabilities[best_index]), 4)

    vectorizer: TfidfVectorizer = model.named_steps["vectorizer"]
    classifier: LogisticRegression = model.named_steps["classifier"]
    analyzer = vectorizer.build_analyzer()
    features = vectorizer.get_feature_names_out()
    vocabulary = vectorizer.vocabulary_
    tokens = sorted(set(analyzer(text)))

    coef_map = classifier.coef_[best_index]
    ranked_terms = []
    for token in tokens:
        feature_index = vocabulary.get(token)
        if feature_index is None:
            continue
        ranked_terms.append((token, float(coef_map[feature_index])))

    ranked_terms.sort(key=lambda item: item[1], reverse=True)
    top_terms = [term for term, score in ranked_terms[:3] if score > 0]

    return {
        "label": label,
        "confidence": confidence,
        "top_terms": top_terms,
        "known_features": len(features),
    }
