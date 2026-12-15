from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.dataPreparation import BuildDataset
from src.models.training import RunRegressionExperiments, RunClassification
from src.visualization.idebMap import CreateIDEBMap


ROOT_PATH = Path(__file__).resolve().parent
RAW_PATH = ROOT_PATH / "src" / "data" / "raw"
PROCESSED_PATH = ROOT_PATH / "src" / "data" / "processed"


GEOJSON_PATH = RAW_PATH / "municipios.geojson"
GEOJSON_CODE_PROPERTY = "cd_geocmu"


def Main():
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

    dataset = BuildDataset(RAW_PATH)

    print("\nDataset:\n")
    print(f"Dimensões: {dataset.shape}")

    print("\nValores ausentes:")
    print(dataset.isna().sum())

    print("\nDuplicados por município:")
    print(dataset["COD"].duplicated().sum())

    print("\nAmostra:")
    print(dataset.head())

    dataset.to_csv(
        PROCESSED_PATH / "FinalDataset.csv",
        sep=";",
        index=False,
        encoding="utf-8"
    )

    results, bestModel = RunRegressionExperiments(dataset)
    results.to_csv(
        PROCESSED_PATH / "ModelComparison.csv",
        sep=";",
        index=False,
        encoding="utf-8"
    )

    RunClassification(dataset)

    if GEOJSON_PATH.exists():
        CreateIDEBMap(
            dataset=dataset,
            geojsonPath=GEOJSON_PATH,
            outputPath=PROCESSED_PATH / "IDEB_Map.html",
            codeProperty=GEOJSON_CODE_PROPERTY
        )

    print("Fim!")


if __name__ == "__main__":
    Main()