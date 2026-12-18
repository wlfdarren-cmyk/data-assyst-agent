import asyncio
import json
import main

CSV = """produit;région;unités vendues;prix unitaire;date
Chaise A;Nord;1 234;25,90;2025-01-15
Table B;Sud;87;149,00;2025-01-20
Chaise A;Sud;540;25,90;2025-02-01
Table B;Nord;;149,00;2025-02-10
Lampe C;Est;1 200;39,50;2025-03-05
Chaise A;Est;12;25,90;2025-03-15
"""


async def run() -> None:
    loaded = await main.load_csv(CSV, "ventes_test.csv")
    cache_id = loaded["cache_id"]
    assert loaded["n_rows"] == 6, loaded["n_rows"]
    assert loaded["delimiter"] == ";"
    assert loaded["columns"][2]["type"] == "number", loaded["columns"][2]
    assert loaded["columns"][2]["missing"] == 1

    described = await main.describe_columns(cache_id)
    prix = next(c for c in described["columns"] if c["name"] == "prix unitaire")
    assert prix["sum"] == 415.2, prix
    assert prix["min"] == 25.9 and prix["max"] == 149.0

    filtered = await main.filter_rows(cache_id, "région", "eq", "Sud")
    assert filtered["matched"] == 2, filtered

    aggregated = await main.aggregate_by_group(
        cache_id,
        group_by=["produit"],
        metric_column="unités vendues",
        agg="sum",
    )
    counts = {g["produit"]: g for g in aggregated["groups"]}
    assert counts["Chaise A"]["sum"] == 1786, counts["Chaise A"]
    assert counts["Table B"]["sum"] == 87
    assert counts["Lampe C"]["sum"] == 1200

    numeric_filter = await main.filter_rows(cache_id, "unités vendues", "gt", "600")
    assert numeric_filter["matched"] == 2, numeric_filter

    contains = await main.filter_rows(cache_id, "produit", "contains", "chaise")
    assert contains["matched"] == 3

    distinct = await main.unique_values(cache_id, "région")
    assert distinct["n_unique"] == 3
    assert distinct["values"][0]["count"] == 2

    preview = await main.preview_rows(cache_id, n=2, offset=4)
    assert len(preview["rows"]) == 2 and preview["rows"][0]["produit"] == "Lampe C"

    with_filters = await main.aggregate_by_group(
        cache_id,
        group_by=["région"],
        metric_column="prix unitaire",
        agg="mean",
        filters=[{"column": "produit", "operator": "eq", "value": "Chaise A"}],
    )
    nord = next(g for g in with_filters["groups"] if g["région"] == "Nord")
    assert nord["mean"] == 25.9, nord

    try:
        await main.filter_rows(cache_id, "colonne_bidon", "eq", "x")
        raise SystemExit("devait échouer")
    except ValueError as error:
        assert "Colonne inconnue" in str(error)

    try:
        await main.aggregate_by_group(cache_id, group_by=["produit"], agg="quantile")
        raise SystemExit("devait échouer")
    except ValueError as error:
        assert "Agrégat inconnu" in str(error)

    print("TOUS LES TESTS PASSENT")


asyncio.run(run())
