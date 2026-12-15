# IDEB Analyzis

## Instalação

```bash
python -m pip install -r requirements.txt
```

## Execução

Na raiz do projeto:

```bash
python Main.py
```

## Arquivos de Entrada

Coloque os CSVs originais em `src/data/raw`:

- `ideb.csv`
- `renda.csv` (Tabela 10295)
- `afabetizacao.csv` (Tabela 9543)
- `populacao.csv` (Tabela 10058)
- `urbanizacao.csv` (Tabela 9923)
- `escolas.csv` (microdados_ed_basica_2022)

Para gerar o mapa, coloque também ``municipios.geojson` nessa pasta.

## GeoJSON municipal

O mapa espera um GeoJSON com uma feição por município e uma propriedade de código IBGE chamada `CD_MUN`. Se o arquivo usar outro nome de propriedade, altere ``GEOJSON_CODE_PROPERTY` em `Main.py`

Use uma malha municipal oficial do IBGE, preferencialmente compatível com
os códigos de 7 dígitos usados nos dados do IDEB.

## Saídas

Os arquivos são gravados em `src/data/processed/`:

- `FinalDataset.csv`
- `ModelComparison.csv`
- `IDEB_Map.html` (Quando GeoJSON estiver disponível)

Abra `IDEB_Map.html` no navegador.

## Decisões metodológicas importantes

- O conjunto de teste fica separado da validação cruzada.
- A comparação dos modelos usa K-Fold apenas no conjunto de treinamento.
- A imputação é realizada dentro dos pipelines, evitando ajustar o imputador com os dados de teste.
- O modelo selecionado é definido pelo MAE médio de validação cruzada.
- O mapa representa o IDEB observado, não as previsões do modelo.

## Verificações que ainda exigem confirmação dos dados originais

1. Confirme que `ìdeb.csv` já está filtrado para Anos Iniciais, ano de 2023 e rede pública. O código interrompe a execução se houver mais de uma linha por município.
2. Confirme a unidade da coluna `Total` da tabela alfabetizacao. O nome da coluna, sozinho, não garante que seja uma taxa percentual.
3. Confirme a compatibilidade temporal de cada tabela.
4. Confirme se os valores ausentes de `IN_INTERNET` devem ser tratados como desconhecidos, e não como ausência de internet.
5. Confirme que a tabela de população e a tabela de urbanização usam
   o mesmo recorte territorial e ano de referência esperado.
6. Os limites das classes de classificação (5.2, 6.0 e 6.5) são
   provisórios e precisam de justificativa.

## Atenção sobre o mapa

O mapa colore os municípios pelo IDEB observado em 2023:
vermelho = menor IDEB; azul = maior IDEB. Municípios sem correspondência
no conjunto de dados aparecem em cinza.

O tooltip padrão do GeoJSON mostra o código IBGE. Para exibir nome, UF e
IDEB diretamente no tooltip, a malha deve conter propriedades de município
e o código pode ser adaptado para essas propriedades.