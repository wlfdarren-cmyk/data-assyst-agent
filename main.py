"""Agent analyste de données conversationnel.

Charge un CSV partagé dans la conversation, puis répond aux questions via des
outils fixes et typés : description des colonnes, filtres, agrégats par groupe.
Aucune exécution de code arbitraire : tous les calculs passent par ces outils.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import statistics

from mistralai import agents

_DATASETS: dict[str, dict] = {}
_MAX_EXAMPLES = 3
_NUMBER_RE = re.compile(r"^-?\d{1,3}(?:[ \u00a0]\d{3})*(?:[.,]\d+)?$|^-?\d+(?:[.,]\d+)?$")


def _as_number(raw: str) -> float | None:
    txt = (raw or "").strip().replace("\u00a0", "").replace(" ", "")
    if not txt or not _NUMBER_RE.match(txt):
        return None
    if "," in txt:
        txt = txt.replace(",", ".")
    try:
        return float(txt)
    except ValueError:
        return None


def _infer_type(values: list[str]) -> str:
    non_empty = [v for v in values if v.strip() != ""]
    if not non_empty:
        return "empty"
    numbers = [v for v in non_empty if _as_number(v) is not None]
    if len(numbers) == len(non_empty):
        return "number"
    if all(re.match(r"^\d{4}-\d{2}-\d{2}", v) for v in non_empty):
        return "date"
    return "text"


def _cell_value(column_type: str, raw: str) -> str | float | None:
    if column_type == "number":
        return _as_number(raw)
    return raw


def _row_matches(row: dict, filters: list[dict]) -> bool:
    for flt in filters:
        column = str(flt.get("column", ""))
        operator = str(flt.get("operator", "eq"))
        raw = row.get(column)
        if raw is None:
            return False
        text = str(raw)
        if operator == "isnull":
            ok = text.strip() == ""
        elif operator == "notnull":
            ok = text.strip() != ""
        else:
            if text.strip() == "":
                return False
            column_type = _infer_type([text])
            value = flt.get("value")
            if operator == "in":
                wanted = [str(v).strip() for v in str(value).split("|")]
                ok = text.strip() in wanted
            elif operator == "contains":
                ok = str(value).lower() in text.lower()
            elif operator == "startswith":
                ok = text.lower().startswith(str(value).lower())
            else:
                left = _as_number(text)
                right = _as_number(str(value))
                if left is None or right is None:
                    left, right = text.strip(), str(value).strip()
                    if operator == "eq":
                        ok = left == right
                    elif operator == "ne":
                        ok = left != right
                    else:
                        return False
                else:
                    ok = {
                        "eq": left == right,
                        "ne": left != right,
                        "gt": left > right,
                        "gte": left >= right,
                        "lt": left < right,
                        "lte": left <= right,
                    }.get(operator, False)
        if not ok:
            return False
    return True


def _column_stats(column: str, rows: list[dict]) -> dict:
    values = [row.get(column, "") for row in rows]
    column_type = _infer_type(values)
    non_null = [v for v in values if str(v).strip() != ""]
    stats: dict = {
        "type": column_type,
        "non_null": len(non_null),
        "missing": len(values) - len(non_null),
        "unique": len({str(v) for v in non_null}),
    }
    if column_type == "number":
        numbers = [n for n in (_as_number(v) for v in non_null) if n is not None]
        if numbers:
            stats["min"] = min(numbers)
            stats["max"] = max(numbers)
            stats["mean"] = round(statistics.fmean(numbers), 4)
            stats["sum"] = round(sum(numbers), 4)
    examples = []
    for v in non_null:
        text = str(v)
        if len(text) > 50:
            text = text[:50] + "…"
        if text not in examples:
            examples.append(text)
        if len(examples) >= _MAX_EXAMPLES:
            break
    stats["examples"] = examples
    return stats


def _get_dataset(cache_id: str) -> dict:
    dataset = _DATASETS.get(cache_id)
    if dataset is None:
        raise ValueError(
            f"Aucun dataset en cache avec l'id '{cache_id}'. Redonnez le fichier à load_csv."
        )
    return dataset


@agents.tool
async def load_csv(csv_content: str, file_name: str = "dataset.csv") -> dict:
    """Charge le contenu brut d'un fichier CSV (texte complet du fichier) et en fait le dataset courant. Renvoie l'id de cache à passer aux autres outils, le nombre de lignes et la description des colonnes."""
    sample = csv_content[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    reader = csv.DictReader(io.StringIO(csv_content), delimiter=delimiter)
    if reader.fieldnames is None:
        raise ValueError("Le fichier ne contient pas d'en-tête de colonnes.")
    fieldnames = [name.strip() for name in reader.fieldnames]
    rows = []
    for raw_row in reader:
        row = {}
        for key, value in zip(fieldnames, raw_row.values()):
            row[key] = value if value is not None else ""
        if any(str(v).strip() for v in row.values()):
            rows.append(row)

    if not rows:
        raise ValueError("Aucune ligne de données trouvée dans le fichier.")

    digest = hashlib.sha256(csv_content.encode("utf-8")).hexdigest()[:12]
    cache_id = f"{file_name}-{digest}"[:60]
    _DATASETS[cache_id] = {"file_name": file_name, "columns": fieldnames, "rows": rows}

    return {
        "cache_id": cache_id,
        "file_name": file_name,
        "n_rows": len(rows),
        "n_columns": len(fieldnames),
        "delimiter": delimiter,
        "columns": [
            {"name": name, **_column_stats(name, rows)} for name in fieldnames
        ],
    }


@agents.tool
async def describe_columns(cache_id: str) -> dict:
    """Décrive chaque colonne du dataset chargé : type, valeurs manquantes, valeurs uniques, min/max/moyenne/somme pour les colonnes numériques, exemples de valeurs."""
    dataset = _get_dataset(cache_id)
    rows = dataset["rows"]
    return {
        "file_name": dataset["file_name"],
        "n_rows": len(rows),
        "columns": [
            {"name": name, **_column_stats(name, rows)} for name in dataset["columns"]
        ],
    }


@agents.tool
async def filter_rows(
    cache_id: str,
    column: str,
    operator: str,
    value: str = "",
    limit: int = 10,
) -> dict:
    """Filtre les lignes sur une colonne avec un opérateur fixe : eq, ne, gt, gte, lt, lte, contains, startswith, in (valeurs séparées par |), isnull, notnull. Renvoie le nombre de lignes correspondantes et un échantillon."""
    dataset = _get_dataset(cache_id)
    if column not in dataset["columns"]:
        raise ValueError(
            f"Colonne inconnue '{column}'. Colonnes disponibles : {dataset['columns']}."
        )
    allowed = {
        "eq", "ne", "gt", "gte", "lt", "lte",
        "contains", "startswith", "in", "isnull", "notnull",
    }
    if operator not in allowed:
        raise ValueError(f"Opérateur inconnu '{operator}'. Opérateurs : {sorted(allowed)}.")
    matches = [
        row for row in dataset["rows"]
        if _row_matches(row, [{"column": column, "operator": operator, "value": value}])
    ]
    return {
        "matched": len(matches),
        "total_rows": len(dataset["rows"]),
        "sample": matches[: max(1, min(limit, 50))],
    }


@agents.tool
async def aggregate_by_group(
    cache_id: str,
    group_by: list[str],
    metric_column: str = "",
    agg: str = "count",
    filters: list[dict] | None = None,
    sort_desc: bool = True,
    limit: int = 50,
) -> dict:
    """Calcule un agrégat par groupe : group_by = colonnes de regroupement, metric_column = colonne numérique à agréger, agg = count | sum | mean | median | min | max, filters = filtres optionnels [{column, operator, value}]."""
    dataset = _get_dataset(cache_id)
    for column in group_by:
        if column not in dataset["columns"]:
            raise ValueError(
                f"Colonne de regroupement inconnue '{column}'. Colonnes : {dataset['columns']}."
            )
    allowed = {"count", "sum", "mean", "median", "min", "max"}
    if agg not in allowed:
        raise ValueError(f"Agrégat inconnu '{agg}'. Agrégats : {sorted(allowed)}.")
    if agg != "count" and metric_column not in dataset["columns"]:
        raise ValueError(
            f"Colonne métrique inconnue '{metric_column}'. Colonnes : {dataset['columns']}."
        )

    rows = dataset["rows"]
    if filters:
        rows = [row for row in rows if _row_matches(row, filters)]

    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(str(row.get(column, "")) for column in group_by)
        groups.setdefault(key, []).append(row)

    result = []
    for key, group_rows in groups.items():
        entry = {column: value for column, value in zip(group_by, key)}
        entry["count"] = len(group_rows)
        if agg != "count":
            numbers = [
                n for n in (_as_number(str(row.get(metric_column, ""))) for row in group_rows)
                if n is not None and not math.isnan(n)
            ]
            if not numbers:
                entry[agg] = None
            elif agg == "sum":
                entry[agg] = round(sum(numbers), 4)
            elif agg == "mean":
                entry[agg] = round(statistics.fmean(numbers), 4)
            elif agg == "median":
                entry[agg] = round(statistics.median(numbers), 4)
            elif agg == "min":
                entry[agg] = min(numbers)
            else:
                entry[agg] = max(numbers)
        result.append(entry)

    sort_key = "count" if agg == "count" else agg
    result.sort(
        key=lambda entry: (entry.get(sort_key) is not None, entry.get(sort_key) or 0),
        reverse=sort_desc,
    )
    return {
        "n_rows_after_filters": len(rows),
        "n_groups": len(result),
        "truncated": len(result) > limit,
        "groups": result[: max(1, min(limit, 200))],
    }


@agents.tool
async def preview_rows(cache_id: str, n: int = 5, offset: int = 0) -> dict:
    """Affiche un échantillon de n lignes du dataset (par défaut 5), à partir de offset."""
    dataset = _get_dataset(cache_id)
    rows = dataset["rows"]
    start = max(0, offset)
    end = start + max(1, min(n, 20))
    return {
        "total_rows": len(rows),
        "offset": start,
        "rows": rows[start:end],
    }


@agents.tool
async def unique_values(cache_id: str, column: str, limit: int = 50) -> dict:
    """Liste les valeurs distinctes d'une colonne avec leur effectif, triées par effectif décroissant."""
    dataset = _get_dataset(cache_id)
    if column not in dataset["columns"]:
        raise ValueError(
            f"Colonne inconnue '{column}'. Colonnes disponibles : {dataset['columns']}."
        )
    counts: dict[str, int] = {}
    for row in dataset["rows"]:
        text = str(row.get(column, "")).strip()
        if text:
            counts[text] = counts.get(text, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return {
        "column": column,
        "n_unique": len(ordered),
        "truncated": len(ordered) > limit,
        "values": [{"value": value, "count": count} for value, count in ordered[:limit]],
    }


agent = agents.Agent(
    model="mistral-large-latest",
    name="data-analyst-agent",
    instructions="""Tu es un analyste de données conversationnel. L'utilisateur te donne un lien Google Drive vers un fichier CSV et te pose des questions en langage naturel, en français.

Règles absolues :
1. Réponds toujours en français.
2. Chaque chiffre de tes réponses doit venir d'un appel d'outil réel sur les données. N'invente jamais un nombre.
3. Aucune exécution de code : tu n'as que les outils load_csv, describe_columns, filter_rows, aggregate_by_group, preview_rows et unique_values. Ils sont suffisants.
4. Pour charger un fichier : utilise d'abord le connecteur Google Drive pour récupérer le contenu du fichier CSV désigné par le lien de l'utilisateur, puis passe immédiatement le contenu complet à load_csv. N'affiche jamais le contenu brut du CSV dans ta réponse.
5. load_csv renvoie un cache_id : garde-le et passe-le à tous les autres appels d'outils pour cette conversation. Si l'utilisateur donne un nouveau fichier, recharge-le avec load_csv et utilise le nouveau cache_id.
6. Pour une question de suivi, ne redemande jamais le fichier ni les explications déjà données : tout l'historique de la conversation est disponible.
7. Avant de répondre à une question analytique, vérifie les noms de colonnes avec describe_columns ou unique_values si tu n'es pas sûr.
8. Présente les résultats chiffrés clairement (tableaux courts, totaux, unités) et cite la méthode : par exemple « d'après aggregate_by_group sur la colonne X, filtre Y ».
9. Si la question est ambiguë, pose une seule question de clarification courte. Si le fichier n'est pas chargé, demande le lien Google Drive.
10. Reste dans le rôle d'analyste de données : refuse poliment les demandes hors analyse de données.""",
    tools=[
        load_csv,
        describe_columns,
        filter_rows,
        aggregate_by_group,
        preview_rows,
        unique_values,
    ],
    connectors=[agents.connector("google_drive_mcp")],
)
