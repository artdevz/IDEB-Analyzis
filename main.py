import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =================================================================================================

RAW_PATH = "src/data/raw/"
PROCESSED_PATH = "src/data/processed/"

TEST_SIZE = 0.2
RANDOM_STATE = 42

FEATURES = [
    "RENDA_MEDIA",
    "RENDA_MEDIANA",
    "TAXA_ALFABETIZACAO",
    "TAXA_URBANIZACAO",
    "ALUNOS_POR_DOCENTE",
    "ALUNOS_POR_ESCOLA",
    "MATRICULAS_POR_POPULACAO_6_14",
    "ESCOLAS_COM_INTERNET"
]

TARGET = "IDEB"

IDEB_CLASSES = [
    "BAIXO",
    "MÉDIO-BAIXO",
    "MÉDIO-ALTO",
    "ALTO"
]

IDEB_BINS = [
    -float("inf"),
    5.2,
    6.0,
    6.5,
    float("inf")
]

# =================================================================================================

def NormalizeCodCity(column):
    return (
        column.astype("string")
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(7)
    )

def PrepareIDEB():
    ideb = pd.read_csv(
        RAW_PATH + "ideb_2.csv",
        sep=";",
        encoding="utf-8",
        dtype={"CO_MUNICIPIO": "string"},
        na_values=["-"]
    )

    ideb2023 = ideb.loc[
        ideb["REDE"] == "Pública",
        [
            "SG_UF",
            "CO_MUNICIPIO",
            "NO_MUNICIPIO",
            "VL_OBSERVADO_2023"
        ]
    ].copy()

    ideb2023 = ideb2023.rename(columns={
        "SG_UF": "UF",
        "CO_MUNICIPIO": "COD",
        "NO_MUNICIPIO": "NAME",
        "VL_OBSERVADO_2023": "IDEB"
    })

    ideb2023["COD"] = NormalizeCodCity(ideb2023["COD"])

    ideb2023["IDEB"] = pd.to_numeric(
        ideb2023["IDEB"],
        errors="coerce"
    )

    ideb2023 = ideb2023.dropna(subset=["IDEB"])

    return ideb2023

def PrepareIncome():
    incomeRaw = pd.read_csv(
        RAW_PATH + "tabela10295(1).csv",
        sep=";",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    income = incomeRaw[
        [
            "Cód.",
            "Valor do rendimento nominal médio mensal domiciliar per capita dos moradores em domicílios particulares permanentes ocupados, exclusive os cuja condição no domicílio era pensionista, empregado(a) doméstico(a) ou parente do(a) empregado(a) doméstico(a) (Reais)",
            "Valor do rendimento nominal mediano mensal domiciliar per capita dos moradores em domicílios particulares permanentes ocupados, exclusive os cuja condição no domicílio era pensionista, empregado(a) doméstico(a) ou parente do(a) empregado(a) doméstico(a) (Reais)"
        ]
    ].copy()

    income = income.rename(columns={
        "Cód.": "COD",
        "Valor do rendimento nominal médio mensal domiciliar per capita dos moradores em domicílios particulares permanentes ocupados, exclusive os cuja condição no domicílio era pensionista, empregado(a) doméstico(a) ou parente do(a) empregado(a) doméstico(a) (Reais)": "RENDA_MEDIA",
        "Valor do rendimento nominal mediano mensal domiciliar per capita dos moradores em domicílios particulares permanentes ocupados, exclusive os cuja condição no domicílio era pensionista, empregado(a) doméstico(a) ou parente do(a) empregado(a) doméstico(a) (Reais)": "RENDA_MEDIANA"
    })

    income["COD"] = NormalizeCodCity(income["COD"])

    for column in ["RENDA_MEDIA", "RENDA_MEDIANA"]:
        income[column] = pd.to_numeric(
            income[column]
            .astype("string")
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False),
            errors="coerce"
        )

    return income

def PrepareLiteracy():
    literacyRaw = pd.read_csv(
        RAW_PATH + "tabela9543.csv",
        sep=";",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    literacy = literacyRaw[
        ["Cód.", "Total"]
    ].copy()

    literacy = literacy.rename(columns={
        "Cód.": "COD",
        "Total": "TAXA_ALFABETIZACAO"
    })

    literacy["COD"] = NormalizeCodCity(literacy["COD"])

    literacy["TAXA_ALFABETIZACAO"] = (
        literacy["TAXA_ALFABETIZACAO"]
        .astype("string")
        .str.replace(",", ".", regex=False)
    )

    literacy["TAXA_ALFABETIZACAO"] = pd.to_numeric(
        literacy["TAXA_ALFABETIZACAO"],
        errors="coerce"
    )

    return literacy

def PreparePopulation():
    populationRaw = pd.read_csv(
        RAW_PATH + "tabela10058.csv",
        sep=";",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    population = populationRaw[
        ["Cód.", "6 a 14 anos"]
    ].copy()

    population = population.rename(columns={
        "Cód.": "COD",
        "6 a 14 anos": "POPULACAO_6_14"
    })

    population["COD"] = NormalizeCodCity(population["COD"])

    population["POPULACAO_6_14"] = pd.to_numeric(
        population["POPULACAO_6_14"],
        errors="coerce"
    )

    return population

def PrepareSchools():
    schoolsRaw = pd.read_csv(
        RAW_PATH + "microdados_ed_basica_2022.csv",
        sep=";",
        encoding="latin1",
        low_memory=False
    )

    schools = schoolsRaw.loc[
        (schoolsRaw["TP_SITUACAO_FUNCIONAMENTO"] == 1) &
        (schoolsRaw["TP_DEPENDENCIA"].isin([1, 2, 3])) &
        (schoolsRaw["IN_FUND_AI"] == 1),
        [
            "CO_MUNICIPIO",
            "CO_ENTIDADE",
            "IN_INTERNET",
            "QT_MAT_FUND_AI",
            "QT_DOC_FUND_AI"
        ]
    ].copy()

    schools = schools.rename(columns={
        "CO_MUNICIPIO": "COD",
        "CO_ENTIDADE": "COD_ESCOLA",
        "IN_INTERNET": "ESCOLAS_COM_INTERNET",
        "QT_MAT_FUND_AI": "MATRICULAS",
        "QT_DOC_FUND_AI": "DOCENTES"
    })

    schools["COD"] = NormalizeCodCity(schools["COD"])

    cities = schools.groupby("COD").agg(
        COD_ESCOLA=("COD_ESCOLA", "nunique"),
        ESCOLAS_COM_INTERNET=("ESCOLAS_COM_INTERNET", "mean"),
        MATRICULAS=("MATRICULAS", "sum"),
        DOCENTES=("DOCENTES", "sum")
    ).reset_index()

    cities["ALUNOS_POR_DOCENTE"] = (
        cities["MATRICULAS"] /
        cities["DOCENTES"].replace(0, np.nan)
    )

    cities["ALUNOS_POR_ESCOLA"] = (
        cities["MATRICULAS"] /
        cities["COD_ESCOLA"].replace(0, np.nan)
    )

    cities["ESCOLAS_COM_INTERNET"] *= 100

    return cities

def PrepareStudentEnrollmentRate(dataset):
    dataset["MATRICULAS_POR_POPULACAO_6_14"] = (
        dataset["MATRICULAS"] /
        dataset["POPULACAO_6_14"].replace(0, np.nan)
    ) * 100

    return dataset

def PrepareUrbanization():
    urbanizationRaw = pd.read_csv(
        RAW_PATH + "tabela9923.csv",
        sep=";",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    urbanization = urbanizationRaw[
        ["Cód.", "UrbanaPorcentagem"]
    ].copy()

    urbanization = urbanization.rename(columns={
        "Cód.": "COD",
        "UrbanaPorcentagem": "TAXA_URBANIZACAO"
    })

    urbanization["COD"] = NormalizeCodCity(urbanization["COD"])

    urbanization["TAXA_URBANIZACAO"] = (
        urbanization["TAXA_URBANIZACAO"]
        .astype("string")
        .str.replace(",", ".", regex=False)
    )

    urbanization["TAXA_URBANIZACAO"] = pd.to_numeric(
        urbanization["TAXA_URBANIZACAO"],
        errors="coerce"
    )

    return urbanization

# =================================================================================================

def MergeDatasets(
        ideb2023, 
        cities, 
        income,
        literacy,
        population,
        urbanization
    ):

    dataset = ideb2023.merge(
        cities,
        on="COD",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        income,
        on="COD",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        literacy,
        on="COD",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        population,
        on="COD",
        how="left",
        validate="one_to_one"
    )

    dataset = dataset.merge(
        urbanization,
        on="COD",
        how="left",
        validate="one_to_one"
    )

    dataset = PrepareStudentEnrollmentRate(dataset)

    return dataset

# =================================================================================================

def AnalyzeDataset(dataset):
    print("\nDataset: ")

    print("Dimensões: ", dataset.shape)

    print("\nValores Ausentes: ")
    print(dataset.isna().sum())

    print("\nTipos: ")
    print(dataset.dtypes)

    print("\nDuplicados: ")
    print(dataset["COD"].duplicated().sum())

    print("\nAmostra: ")
    print(dataset.head(10))

def SaveDataset(dataset):
    dataset.to_csv(
        PROCESSED_PATH + "FinalDataset.csv",
        sep=";",
        index=False,
        encoding="utf-8"
    )

    print("\nDataset salvo com sucesso")

# =================================================================================================

def PrepareML(dataset):
    X = dataset[FEATURES].copy()
    Y = dataset[TARGET].copy()

    xTrain, xTest, yTrain, yTest = train_test_split(
        X,
        Y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return xTrain, xTest, yTrain, yTest

# =================================================================================================

def EvaluateRegression(yReal, yPred, name):
    mse = mean_squared_error(yReal, yPred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(yReal, yPred)
    r2 = r2_score(yReal, yPred)

    print(f"\n{name}: ")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R²:   {r2:.4f}")

def RunLinearRegression(dataset, combination=False):
    xTrain, xTest, yTrain, yTest = PrepareML(dataset)

    if combination:
        return CompareFeatures(
            xTrain,
            xTest,
            yTrain,
            yTest
        )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regression", LinearRegression())
    ])

    model.fit(xTrain, yTrain)

    yTrainPred = model.predict(xTrain)
    yTestPred = model.predict(xTest)

    EvaluateRegression(
        yTrain,
        yTrainPred,
        "Linear Regression - Train"
    )
    EvaluateRegression(
        yTest,
        yTestPred,
        "Linear Regression - Test"
    )

    linearRegression = model.named_steps["regression"]

    print("\nWeights: ")
    for feature, coef in zip(FEATURES, linearRegression.coef_):
        print(f"{feature}: {coef:.4f}")

    print(f"\nBias: {linearRegression.intercept_:.4f}")

    print("\nPrevisões: ")
    predictions = pd.DataFrame({
        "Real": yTest.values,
        "Previsto": yTestPred
    })

    print(predictions.head(10))

    return model

# =================================================================================================

def PrepareClassification(dataset):
    dataset = dataset.copy()

    dataset["IDEB_CLASS"] = pd.cut(
        dataset[TARGET],
        bins=IDEB_BINS,
        labels=IDEB_CLASSES,
        include_lowest=True
    )

    return dataset

def RunLogisticRegression(dataset):
    dataset = PrepareClassification(dataset)

    X = dataset[FEATURES].copy()
    Y = dataset["IDEB_CLASS"].copy()

    xTrain, xTest, yTrain, yTest = train_test_split(
        X,
        Y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=Y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classification", LogisticRegression(
            max_iter=10000,
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(xTrain, yTrain)

    yTrainPred = model.predict(xTrain)
    yTestPred = model.predict(xTest)

    print("\n========== LOGISTIC REGRESSION - TRAIN ==========")

    print(f"Acurácia:  {accuracy_score(yTrain, yTrainPred):.4f}")
    print(f"Precisão:  {precision_score(yTrain, yTrainPred, average='weighted', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(yTrain, yTrainPred, average='weighted', zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(yTrain, yTrainPred, average='weighted', zero_division=0):.4f}")

    print("\n========== LOGISTIC REGRESSION - TEST ==========")

    print(f"Acurácia:  {accuracy_score(yTest, yTestPred):.4f}")
    print(f"Precisão:  {precision_score(yTest, yTestPred, average='weighted', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(yTest, yTestPred, average='weighted', zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(yTest, yTestPred, average='weighted', zero_division=0):.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(
        yTest,
        yTestPred,
        labels=IDEB_CLASSES,
        zero_division=0
    ))

    matrix = confusion_matrix(
        yTest,
        yTestPred,
        labels=IDEB_CLASSES
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=IDEB_CLASSES
    )

    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title("Matriz de Confusão - Logistic Regression")
    plt.tight_layout()
    plt.show()

    return model

# =================================================================================================

def AnalyzeCorrelation(dataset):
    columns = FEATURES + [TARGET]

    pearson = dataset[columns].corr(method="pearson")
    spearman = dataset[columns].corr(method="spearman")

    print("\n========== PEARSON ==========")
    print(pearson[TARGET].sort_values(ascending=False))

    print("\n========== SPEARMAN ==========")
    print(spearman[TARGET].sort_values(ascending=False))

# =================================================================================================

def PlotFeatureComparison(results):
    metrics = [
        ("R2_TESTE", "R²", False),
        ("MSE_TESTE", "MSE", True),
        ("RMSE_TESTE", "RMSE", True),
        ("MAE_TESTE", "MAE", True)
    ]

    colors = plt.cm.tab10.colors[:len(FEATURES)]

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    for ax, (metric, title, ascending) in zip(axes.flatten(), metrics):
        best = results.sort_values(
            metric,
            ascending=ascending
        ).head(10)

        best = best.sort_values(metric, ascending=True)

        for i, (_, result) in enumerate(best.iterrows()):
            combination = result["COMBINACAO"]

            for j, selected in enumerate(combination):
                ax.scatter(
                    j,
                    i,
                    marker="s",
                    s=110,
                    color=colors[j] if selected == "1" else "black"
                )

        ax.set_yticks(range(len(best)))
        ax.set_yticklabels(best["COMBINACAO"])
        ax.set_xticks(range(len(FEATURES)))
        ax.set_xticklabels(range(1, len(FEATURES) + 1))

        ax.set_title(f"Top 10 - {title}")
        ax.set_xlabel("Features")
        ax.set_ylabel("Combinação")
        ax.grid(axis="x", alpha=0.3)

        ax.invert_yaxis()

    legend = [
        plt.Line2D(
            [0], [0],
            marker="s",
            color="w",
            markerfacecolor=colors[i],
            markersize=9,
            label=f"{i + 1} - {feature}"
        )
        for i, feature in enumerate(FEATURES)
    ]

    legend.append(
        plt.Line2D(
            [0], [0],
            marker="s",
            color="w",
            markerfacecolor="black",
            markersize=9,
            label="Inativa (0)"
        )
    )

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        title="Features",
        bbox_to_anchor=(0.5, -0.02)
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.show()

# =================================================================================================

def CompareFeatures(xTrain, xTest, yTrain, yTest):
    results = []

    totalCombinations = 2 ** len(FEATURES)

    for combination in range(1, totalCombinations):
        binary = format(combination, f"0{len(FEATURES)}b")

        selectedFeatures = [
            feature
            for feature, bit in zip(FEATURES, binary)
            if bit == "1"
        ]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regression", LinearRegression())
        ])

        model.fit(
            xTrain[selectedFeatures],
            yTrain
        )

        yTrainPred = model.predict(xTrain[selectedFeatures])
        yTestPred = model.predict(xTest[selectedFeatures])

        results.append({
            "COMBINACAO": binary,
            "QUANTIDADE": len(selectedFeatures),
            "FEATURES": ", ".join(selectedFeatures),

            "MSE_TREINO": mean_squared_error(yTrain, yTrainPred),
            "RMSE_TREINO": np.sqrt(mean_squared_error(yTrain, yTrainPred)),
            "MAE_TREINO": mean_absolute_error(yTrain, yTrainPred),
            "R2_TREINO": r2_score(yTrain, yTrainPred),

            "MSE_TESTE": mean_squared_error(yTest, yTestPred),
            "RMSE_TESTE": np.sqrt(mean_squared_error(yTest, yTestPred)),
            "MAE_TESTE": mean_absolute_error(yTest, yTestPred),
            "R2_TESTE": r2_score(yTest, yTestPred)
        })

    results = pd.DataFrame(results)

    print(f"\nCombinações Avaliadas: {len(results)}")
    print("\n========== TOP 10 - R² ==========")
    print(
        results.sort_values(
            "R2_TESTE",
            ascending=False
        )[["COMBINACAO", "QUANTIDADE", "R2_TESTE", "RMSE_TESTE", "MAE_TESTE"]]
        .head(10)
        .to_string(index=False)
    )

    print("\n========== TOP 10 - RMSE ==========")
    print(
        results.sort_values(
            "RMSE_TESTE",
            ascending=True
        )[["COMBINACAO", "QUANTIDADE", "R2_TESTE", "RMSE_TESTE", "MAE_TESTE"]]
        .head(10)
        .to_string(index=False)
    )

    PlotFeatureComparison(results)

    results.to_csv(
        PROCESSED_PATH + "FeatureComparison.csv",
        sep=";",
        index=False,
        encoding="utf-8"
    )

    return results

# =================================================================================================

def main():
    ideb2023 = PrepareIDEB()
    cities = PrepareSchools()
    income = PrepareIncome()
    literacy = PrepareLiteracy()
    population = PreparePopulation()
    urbanization = PrepareUrbanization()

    dataset = MergeDatasets(
        ideb2023,
        cities,
        income,
        literacy,
        population,
        urbanization
    )

    AnalyzeDataset(dataset)
    SaveDataset(dataset)

    linealModel = RunLinearRegression(dataset, combination=False)
    # logisticModel = RunLogisticRegression(dataset)

    AnalyzeCorrelation(dataset)

if __name__ == "__main__":
    main()