import numpy as np
import pandas as pd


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

def NormalizeCodCity(column):
    return (
        column.astype("string")
        .str.replace(r"\n.0$", "", regex=True)
        .str.strip()
        .str.zfill(7)
    )


def ReadCSV(path, **kwargs):
    return pd.read_csv(path, sep=";", **kwargs)


def ParseBrazilianNumber(column):
    values = column.astype("string").str.strip()
    values = values.str.replace(".", "", regex=False)
    values = values.str.replace(",", ".", regex=False)

    return pd.to_numeric(values, errors="coerce")


def PrepareIDEB(rawPath):
    data = ReadCSV(
        rawPath / "ideb_2.csv",
        encoding="utf-8",
        dtype={"CO_MUNICIPIO": "string"},
        na_values=["-"]
    )

    data = data.loc[
        data["REDE"].eq("Pública"),
        ["SG_UF", "CO_MUNICIPIO", "NO_MUNICIPIO", "VL_OBSERVADO_2023"]
    ].copy()

    data = data.rename(columns={
        "SG_UF": "UF",
        "CO_MUNICIPIO": "COD",
        "NO_MUNICIPIO": "NAME",
        "VL_OBSERVADO_2023": "IDEB"
    })

    data["COD"] = NormalizeCodCity(data["COD"])
    data["IDEB"] = pd.to_numeric(data["IDEB"], errors="coerce")
    data = data.dropna(subset="IDEB")

    if data["COD"].duplicated().any():
        raise ValueError("IDEB contém mais de uma observação por município")

    return data


def PrepareIncome(rawPath):
    data = ReadCSV(
        rawPath / "tabela10295(1).csv",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    meanColumn = (
        "Valor do rendimento nominal médio mensal domiciliar per capita "
        "dos moradores em domicílios particulares permanentes ocupados, "
        "exclusive os cuja condição no domicílio era pensionista, "
        "empregado(a) doméstico(a) ou parente do(a) empregado(a) "
        "doméstico(a) (Reais)"
    )
    medianColumn = (
        "Valor do rendimento nominal mediano mensal domiciliar per capita "
        "dos moradores em domicílios particulares permanentes ocupados, "
        "exclusive os cuja condição no domicílio era pensionista, "
        "empregado(a) doméstico(a) ou parente do(a) empregado(a) "
        "doméstico(a) (Reais)"
    )

    data = data[["Cód.", meanColumn, medianColumn]].copy()
    data = data.rename(columns={
        "Cód.": "COD",
        meanColumn: "RENDA_MEDIA",
        medianColumn: "RENDA_MEDIANA"
    })

    data["COD"] = NormalizeCodCity(data["COD"])
    data["RENDA_MEDIA"] = ParseBrazilianNumber(data["RENDA_MEDIA"])
    data["RENDA_MEDIANA"] = ParseBrazilianNumber(data["RENDA_MEDIANA"])

    return data


def PrepareLiteracy(rawPath):
    data = ReadCSV(
        rawPath / "tabela9543.csv",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    data = data[["Cód.", "Total"]].copy()
    data = data.rename(columns={
        "Cód.": "COD",
        "Total": "TAXA_ALFABETIZACAO"
    })

    data["COD"] = NormalizeCodCity(data["COD"])
    data["TAXA_ALFABETIZACAO"] = ParseBrazilianNumber(
        data["TAXA_ALFABETIZACAO"]
    )

    # IMPORTANTE: confirme no dicionário da tabela 9543 se "Total"
    # representa percentual ou quantidade absoluta. Não use uma contagem
    # como taxa. Este alerta evita interpretar automaticamente a unidade.
    valid = data["TAXA_ALFABETIZACAO"].dropna()
    if not valid.empty and (valid.max() > 100 or valid.min() < 0):
        print(
            "ATENÇÃO: a coluna Total da tabela 9543 contém valores fora "
            "do intervalo 0–100. Confirme sua unidade antes de usá-la "
            "como taxa de alfabetização."
        )

    return data


def PreparePopulation(rawPath):
    data = ReadCSV(
        rawPath / "tabela10058.csv",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    data = data[["Cód.", "6 a 14 anos"]].copy()
    data = data.rename(columns={
        "Cód.": "COD",
        "6 a 14 anos": "POPULACAO_6_14"
    })

    data["COD"] = NormalizeCodCity(data["COD"])
    data["POPULACAO_6_14"] = ParseBrazilianNumber(
        data["POPULACAO_6_14"]
    )

    return data


def PrepareSchools(rawPath):
    data = pd.read_csv(
        rawPath / "microdados_ed_basica_2022.csv",
        sep=";",
        encoding="latin1",
        low_memory=False
    )

    selected = data.loc[
        data["TP_SITUACAO_FUNCIONAMENTO"].eq(1) &
        data["TP_DEPENDENCIA"].isin([1, 2, 3]) & 
        data["IN_FUND_AI"].eq(1),
        [
            "CO_MUNICIPIO",
            "CO_ENTIDADE",
            "IN_INTERNET",
            "QT_MAT_FUND_AI",
            "QT_DOC_FUND_AI"
        ]
    ].copy()

    selected = selected.rename(columns={
        "CO_MUNICIPIO": "COD",
        "CO_ENTIDADE": "COD_ESCOLA",
        "IN_INTERNET": "ESCOLA_TEM_INTERNET",
        "QT_MAT_FUND_AI": "MATRICULAS",
        "QT_DOC_FUND_AI": "DOCENTES"
    })

    selected["COD"] = NormalizeCodCity(selected["COD"])

    for column in [ "ESCOLA_TEM_INTERNET", "MATRICULAS", "DOCENTES" ]:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")

    cities = selected.groupby("COD", as_index=False).agg(
        QUANTIDADE_ESCOLAS=("COD_ESCOLA", "nunique"),
        ESCOLAS_COM_INTERNET=("ESCOLA_TEM_INTERNET", "mean"),
        MATRICULAS=("MATRICULAS", "sum"),
        DOCENTES=("DOCENTES", "sum")
    )

    cities["ALUNOS_POR_DOCENTE"] = (
        cities["MATRICULAS"] / cities["DOCENTES"].replace(0, np.nan)
    )

    cities["ALUNOS_POR_ESCOLA"] = (
        cities["MATRICULAS"]
        / cities["QUANTIDADE_ESCOLAS"].replace(0, np.nan)
    )

    cities["ESCOLAS_COM_INTERNET"] *= 100

    return cities


def PrepareUrbanization(rawPath):
    data = ReadCSV(
        rawPath / "tabela9923.csv",
        encoding="utf-8",
        dtype={"Cód.": "string"}
    )

    data = data[["Cód.", "UrbanaPorcentagem"]].copy()
    data = data.rename(columns={
        "Cód.": "COD",
        "UrbanaPorcentagem": "TAXA_URBANIZACAO"
    })

    data["COD"] = NormalizeCodCity(data["COD"])
    data["TAXA_URBANIZACAO"] = ParseBrazilianNumber(
        data["TAXA_URBANIZACAO"]
    )

    return data


def BuildDataset(rawPath):
    ideb = PrepareIDEB(rawPath)
    schools = PrepareSchools(rawPath)
    income = PrepareIncome(rawPath)
    literacy = PrepareLiteracy(rawPath)
    population = PreparePopulation(rawPath)
    urbanization = PrepareUrbanization(rawPath)

    dataset = ideb
    for source in [schools, income, literacy, population, urbanization]:
        dataset = dataset.merge(
            source,
            on="COD",
            how="left",
            validate="one_to_one"
        )

    dataset["MATRICULAS_POR_POPULACAO_6_14"] = (
        dataset["MATRICULAS"]
        / dataset["POPULACAO_6_14"].replace(0, np.nan)
    ) * 100

    dataset = dataset.replace([np.inf, -np.inf], np.nan)

    duplicated = dataset["COD"].duplicated().sum()
    if duplicated:
        raise ValueError(f"Foram encontrados {duplicated} códigos duplicados.")

    missingFeatures = [column for column in FEATURES if column not in dataset]
    if missingFeatures:
        raise ValueError(f"Features não encontrados: {missingFeatures}")

    return dataset