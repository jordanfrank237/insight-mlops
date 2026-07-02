from pathlib import Path

from src.modeling import train_and_save


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "incidents.csv"
    model_path = project_root / "models" / "incident_classifier.joblib"
    train_and_save(data_path, model_path)
    print(f"Model trained and saved to {model_path}")


if __name__ == "__main__":
    main()
