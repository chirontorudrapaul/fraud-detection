from src.data.data_loader import load_data
from src.data.preprocess import preprocess_data
from src.data.imbalance import handle_imbalance
from src.models.evaluate import evaluate_model
from src.tuning.tuner import tune_model
from src.utils.config import load_config
from src.utils.logger import get_logger

from sklearn.model_selection import train_test_split

import mlflow
import mlflow.sklearn
import joblib

def run_pipeline():
    logger = get_logger()
    config = load_config()

    mlflow.set_experiment("fraud_detection")

    with mlflow.start_run():

        logger.info("Loading dataset...")
        df = load_data(config["data_path"])

        logger.info("Preprocessing...")
        df = preprocess_data(df, config)

        X = df.drop(config["target_column"], axis=1)
        y = df[config["target_column"]]

        logger.info("Handling imbalance...")
        X, y = handle_imbalance(X, y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config["test_size"],
            random_state=config["random_state"]
        )

        logger.info("Hyperparameter tuning...")
        model, best_params = tune_model(X_train, y_train)

        logger.info("Training model...")
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics, report = evaluate_model(y_test, preds, probs)

        logger.info(f"Best Params: {best_params}")
        logger.info(f"Metrics: {metrics}")
        logger.info(f"\n{report}")

        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

        joblib.dump(model, "model.pkl")