import wandb
from pathlib import Path
import tempfile
import os

from utils.config import load_config
from dotenv import load_dotenv
load_dotenv()

def main() -> None:
    config = load_config("wandb_init")
    wandb.login(key=os.getenv("WANDB_API_KEY"))
    with wandb.init(
        project=config["project"],
        job_type="upload-dataset",
        dir=tempfile.gettempdir()
    ):
        artifact = wandb.Artifact(
            name=config["artifact_name"],
            type=config["artifact_type"],
        )
        artifact.add_file(str(Path("utils/data/titanic-dataset.csv")))
        wandb.log_artifact(artifact)


if __name__ == "__main__":
    main()
