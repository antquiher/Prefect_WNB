from dotenv import load_dotenv
load_dotenv()

from prefect import flow, task
from prefect.logging import get_run_logger

import os
import pickle
import tempfile
from pathlib import Path

import pandas as pd
import wandb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from utils.config import load_config


@task(name="Download titanic dataset from W&B")
def load_dataset(run: wandb.sdk.wandb_run.Run, config: dict) -> pd.DataFrame:
    logger = get_run_logger()
    artifact_ref = f"{config['artifact_name']}:{config['artifact_version']}"
    artifact = run.use_artifact(artifact_ref)
    artifact_dir = artifact.download(root=tempfile.gettempdir())
    df = pd.read_csv(os.path.join(artifact_dir, config["dataset_filename"]))
    logger.info(f"Downloaded artifact '{artifact_ref}' with {len(df)} rows")
    return df


@task(name="Process titanic dataset")
def process_dataset(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    logger = get_run_logger()
    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(df["Age"].median())
    if "Fare" in df.columns:
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])
        df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked")

    if "Name" in df.columns:
        df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        df["Title"] = df["Title"].replace(
            {
                "Mlle": "Miss",
                "Ms": "Miss",
                "Mme": "Mrs",
                "Lady": "Rare",
                "Countess": "Rare",
                "Capt": "Rare",
                "Col": "Rare",
                "Don": "Rare",
                "Dr": "Rare",
                "Major": "Rare",
                "Rev": "Rare",
                "Sir": "Rare",
                "Jonkheer": "Rare",
                "Dona": "Rare",
            }
        )
        df = pd.get_dummies(df, columns=["Title"], prefix="Title")

    if "Cabin" in df.columns:
        df["HasCabin"] = df["Cabin"].notna().astype(int)
    else:
        df["HasCabin"] = 0

    if "SibSp" in df.columns and "Parch" in df.columns:
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    drop_columns = ["PassengerId", "Ticket", "Cabin", "Name", *config.get("drop_columns", [])]
    df = df.drop(columns=drop_columns, errors="ignore")

    logger.info(f"Processed dataset: {df.shape[1]} features, {df.shape[0]} rows")
    return df


@task(name="Persist processed dataset to W&B")
def persist_processed_dataset(
    df: pd.DataFrame, run: wandb.sdk.wandb_run.Run, config: dict
) -> None:
    logger = get_run_logger()
    dataset_path = Path(tempfile.gettempdir()) / config["processed_filename"]
    df.to_csv(dataset_path, index=False)
    artifact = wandb.Artifact(
        name=config["processed_artifact_name"],
        type=config["processed_artifact_type"],
    )
    artifact.add_file(str(dataset_path))
    run.log_artifact(artifact)
    logger.info(f"Persisted processed dataset as '{config['processed_artifact_name']}'")


@task(name="Load processed dataset from W&B")
def load_processed_dataset(run: wandb.sdk.wandb_run.Run, config: dict) -> pd.DataFrame:
    logger = get_run_logger()
    artifact_ref = f"{config['processed_artifact_name']}:{config['processed_artifact_version']}"
    artifact = run.use_artifact(artifact_ref)
    artifact_dir = artifact.download(root=tempfile.gettempdir())
    df = pd.read_csv(os.path.join(artifact_dir, config["processed_filename"]))
    logger.info(f"Loaded processed artifact '{artifact_ref}' with {len(df)} rows")
    return df


@task(name="Split dataset into train/test")
def split_dataset(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    logger = get_run_logger()
    target = config["target"]
    features = [
        column
        for column in df.columns
        if column != target and pd.api.types.is_numeric_dtype(df[column])
    ]
    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["test_size"],
        random_state=config["random_state"],
    )
    logger.info(f"Split: {len(X_train)} train, {len(X_test)} test using {len(features)} features")
    return X_train, X_test, y_train, y_test


@task(name="Train KNN model")
def train_knn_model(
    X_train: pd.DataFrame, y_train: pd.Series, config: dict
) -> KNeighborsClassifier:
    logger = get_run_logger()
    model = KNeighborsClassifier(n_neighbors=config["n_neighbors"])
    model.fit(X_train, y_train)
    logger.info(f"Trained KNN with n_neighbors={config['n_neighbors']}")
    return model


@task(name="Evaluate model")
def evaluate_model(
    model: KNeighborsClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    run: wandb.sdk.wandb_run.Run,
) -> dict:
    logger = get_run_logger()
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
    }
    run.log(metrics)
    logger.info(f"Metrics: {metrics}")
    return metrics


@task(name="Register model in W&B")
def register_model(
    model: KNeighborsClassifier,
    run: wandb.sdk.wandb_run.Run,
    config: dict,
) -> None:
    logger = get_run_logger()
    model_path = Path(tempfile.gettempdir()) / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    artifact = wandb.Artifact(
        name=config["model_artifact_name"],
        type=config["model_artifact_type"],
    )
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    logger.info(f"Registered model artifact '{config['model_artifact_name']}'")


@flow(name="Decoupled - Process data")
def process_data_pipeline() -> None:
    config = load_config("f02_config")
    wandb.login(key=os.getenv("WANDB_API_KEY"))
    with wandb.init(
        project=config["project"],
        job_type=config["process_job_type"],
        config=config,
        save_code=True,
        dir=tempfile.gettempdir(),
    ) as run:
        wandb.save(os.path.relpath(__file__)) #Because save_code does not work well with Prefect
        df = load_dataset(run, config)
        df = process_dataset(df, config)
        persist_processed_dataset(df, run, config)


@flow(name="Decoupled - Train model")
def train_model_pipeline() -> None:
    config = load_config("f02_config")
    wandb.login(key=os.getenv("WANDB_API_KEY"))
    with wandb.init(
        project=config["project"],
        job_type=config["train_job_type"],
        config=config,
        save_code=True,
        dir=tempfile.gettempdir(),
    ) as run:
        wandb.save(os.path.relpath(__file__)) #Because save_code does not work well with Prefect  
        df = load_processed_dataset(run, config)
        X_train, X_test, y_train, y_test = split_dataset(df, config)
        model = train_knn_model(X_train, y_train, config)
        evaluate_model(model, X_test, y_test, run)
        register_model(model, run, config)