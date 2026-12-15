import json
from pathlib import Path

import folium
import pandas as pd
from branca.colormap import StepColormap

from src.preprocessing.dataPreparation import NormalizeCodCity


def CreateIDEBMap(dataset, geojsonPath, outputPath, codeProperty="CD_MUN"):
    geojsonPath = Path(geojsonPath)
    outputPath = Path(outputPath)

    with geojsonPath.open("r", encoding="utf-8") as file:
        geojson = json.load(file)

    mapData = dataset[
        ["COD", "NAME", "UF", "IDEB"]
    ].dropna(subset=["IDEB"]).copy()

    mapData["COD"] = NormalizeCodCity(mapData["COD"])
    values = mapData["IDEB"].astype(float)

    minimum = float(values.min())
    maximum = float(values.max())

    if minimum == maximum:
        maximum = minimum + 0.001

    colorScale = StepColormap(
        colors=[
            "#bb0016", # Muito Abaixo
            "#f8733f", # Abaixo da Média
            "#f5e083", # Acima da Média
            "#6ac8ff", # Muito Acima
        ],
        index=[
            0,
            5,
            6,
            7,
            10
        ],
        vmin=minimum,
        vmax=maximum,
        caption="IDEB - Categorias de Desempenho"
    )

    idebByCode = {
        row["COD"]: {
            "name": row["NAME"],
            "uf": row["UF"],
            "ideb": float(row["IDEB"])
        }
        for i, row in mapData.iterrows()
    }

    def GetFeatureCode(feature):
        raw_code = feature.get("properties", {}).get(codeProperty)
        if raw_code is None:
            return None
        
        return NormalizeCodCity(pd.Series([raw_code])).iloc[0]

    for feature in geojson.get("features", []):
        code = GetFeatureCode(feature)
        item = idebByCode.get(code)
        properties = feature.setdefault("properties", {})
        properties["MUNICIPIO"] = item["name"] if item else "Sem dados"
        properties["UF"] = item["uf"] if item else "-"
        properties["IDEB"] = f'{item["ideb"]:.2f}' if item else "Sem dados"

    def StyleFeature(feature):
        code = GetFeatureCode(feature)
        item = idebByCode.get(code)

        if item is None:
            return {
                "fillColor": "#d9d9d9",
                "color": "#777777",
                "weight": 0.25,
                "fillOpacity": 0.25
            }

        return {
            "fillColor": colorScale(item["ideb"]),
            "color": "#555555",
            "weight": 0.25,
            "fillOpacity": 0.82
        }

    def HighlightFeature(i):
        return {
            "weight": 1.5,
            "color": "#222222",
            "fillOpacity": 0.95
        }

    map_object = folium.Map(
        location=[-14.2, -51.9],
        zoom_start=4,
        tiles="CartoDB positron",
        control_scale=True
    )

    def TooltipFields(feature):
        code = GetFeatureCode(feature)
        item = idebByCode.get(code)
        if item is None:
            return f"Código IBGE: {code or 'não identificado'} | IDEB: sem dados"
        return (
            f"{item['name']} - {item['uf']} | "
            f"IDEB: {item['ideb']:.2f}"
        )

    folium.GeoJson(
        geojson,
        name="IDEB por município",
        style_function=StyleFeature,
        highlight_function=HighlightFeature,
        tooltip=folium.GeoJsonTooltip(
            fields=["MUNICIPIO", "UF", "IDEB"],
            aliases=["Município:", "UF:", "IDEB:"],
            localize=True,
            sticky=True
        ),
        popup=folium.GeoJsonPopup(
            fields=["MUNICIPIO", "UF", "IDEB"],
            aliases=["Município:", "UF:", "IDEB:"]
        )
    ).add_to(map_object)

    # Camada adicional com marcadores informativos: ao clicar no polígono,
    # o tooltip identifica o município; os dados completos ficam no CSV.
    colorScale.add_to(map_object)
    folium.LayerControl().add_to(map_object)

    map_object.save(str(outputPath))

    matched = sum(
        1 for feature in geojson.get("features", [])
        if GetFeatureCode(feature) in idebByCode
    )
    print(f"\nMapa salvo em: {outputPath}")
    print(f"Municípios com IDEB encontrados no GeoJSON: {matched}")
    print(
        "Se o número for muito baixo, confira GEOJSON_CODE_PROPERTY "
        "e se os códigos possuem 7 dígitos."
    )

    return map_object