import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

from src.preprocessing.dataPreparation import FEATURES, TARGET


TEST_SIZE = 0.2
RANDOM_STATE = 42
IDEB_CLASSES = ["BAIXO", "MÉDIO-BAIXO", "MÉDIO-ALTO", "ALTO"]
IDEB_BINS = [-np.inf, 5.2, 6.0, 6.5, np.inf]


def BuildRegressionModels():
    return {
        "Dummy": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="mean"))
        ]),

         "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=2,
                loss="huber",
                random_state=RANDOM_STATE
            ))
        ])
    }


def EvaluateRegression(yReal, yPred):
    mse = mean_squared_error(yReal, yPred)

    return {
        "MAE": mean_absolute_error(yReal, yPred),
        "RMSE": np.sqrt(mse),
        "MSE": mse,
        "R2": r2_score(yReal, yPred)
    }


def RunRegressionExperiments(dataset):
    data = dataset.dropna(subset=[TARGET]).copy()
    X = data[FEATURES]
    y = data[TARGET]

    xTrain, xTest, yTrain, yTest = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Cross Validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    results = []
    models = BuildRegressionModels()

    print("\nValidação Cruzada (TREINO)")

    for name, model in models.items():
        scores = cross_validate(
            model,
            xTrain,
            yTrain,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False
        )

        model.fit(xTrain, yTrain)
        predictions = model.predict(xTest)
        testMetrics = EvaluateRegression(yTest, predictions)

        row = {
            "MODELO": name,
            "CV_MAE": -scores["test_mae"].mean(),
            "CV_MAE_STD": scores["test_mae"].std(),
            "CV_RMSE": -scores["test_rmse"].mean(),
            "CV_R2": scores["test_r2"].mean(),
            "TEST_MAE": testMetrics["MAE"],
            "TEST_RMSE": testMetrics["RMSE"],
            "TEST_R2": testMetrics["R2"]
        }
        results.append(row)

        print(
            f"{name}: CV MAE={row['CV_MAE']:.4f} "
            f"(±{row['CV_MAE_STD']:.4f}) | "
            f"Teste MAE={row['TEST_MAE']:.4f} | "
            f"Teste R²={row['TEST_R2']:.4f}"
        )

    results = pd.DataFrame(results).sort_values("CV_MAE")
    bestName = results.iloc[0]["MODELO"]
    bestModel = models[bestName]

    print(f"\nMelhor modelo pela validação cruzada: {bestName}")
    print("\nResultados no Teste")
    print(results.to_string(index=False))

    return results, bestModel


def RunClassification(dataset):
    data = dataset.copy()
    data["IDEB_CLASS"] = pd.cut(
        data[TARGET],
        bins=IDEB_BINS,
        labels=IDEB_CLASSES,
        include_lowest=True
    )
    data = data.dropna(subset=["IDEB_CLASS"])

    print("\nDistribuição das Classes:")
    print(data["IDEB_CLASS"].value_counts().reindex(IDEB_CLASSES))

    X = data[FEATURES]
    y = data["IDEB_CLASS"]

    xTrain, xTest, yTrain, yTest = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=5000,
            class_weight=None,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(xTrain, yTrain)
    predictions = model.predict(xTest)

    print("\nClassificação - TESTE")
    print(f"Accuracy: {accuracy_score(yTest, predictions):.4f}")
    print(
        f"Precision macro: "
        f"{precision_score(yTest, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        f"Recall macro: "
        f"{recall_score(yTest, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        f"F1 macro: "
        f"{f1_score(yTest, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        f"F1 weighted: "
        f"{f1_score(yTest, predictions, average='weighted', zero_division=0):.4f}"
    )
    print(classification_report(
        yTest,
        predictions,
        labels=IDEB_CLASSES,
        zero_division=0
    ))

    ConfusionMatrixDisplay.from_predictions(
        yTest,
        predictions,
        labels=IDEB_CLASSES,
        display_labels=IDEB_CLASSES,
        xticks_rotation=45,
        cmap="Blues"
    )

    plt.title("Matriz de confusão - Logistic Regression")
    plt.tight_layout
    plt.show()

    return model