#  Copyright (c) "Neo4j"
#  Neo4j Sweden AB [https://neo4j.com]
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#      https://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import neo4j
import pytest
from neo4j import Query
from neo4j.exceptions import ClientError

from neo4j_graphrag.schema import (
    BASE_ENTITY_LABEL,
    BASE_KG_BUILDER_LABEL,
    EXCLUDED_LABELS,
    EXCLUDED_RELS,
    INDEX_QUERY,
    LIST_LIMIT,
    NODE_PROPERTIES_QUERY,
    REL_PROPERTIES_QUERY,
    REL_QUERY,
    get_schema,
    get_schema_async,
    get_structured_schema,
    get_structured_schema_async,
    query_database_async,
)


def _record(data: dict[str, Any]) -> MagicMock:
    record = MagicMock()
    record.data.return_value = data
    return record


def _schema_records(query: Query, **kwargs: Any) -> MagicMock:
    """Fake AsyncDriver.execute_query result for each schema query."""
    text = query.text
    rows: list[dict[str, Any]]
    if text == NODE_PROPERTIES_QUERY:
        rows = [
            {
                "output": {
                    "properties": [{"property": "property_a", "type": "STRING"}],
                    "label": "LabelA",
                }
            }
        ]
    elif text == REL_PROPERTIES_QUERY:
        rows = [
            {
                "output": {
                    "type": "REL_TYPE",
                    "properties": [{"property": "rel_prop", "type": "STRING"}],
                }
            }
        ]
    elif text == REL_QUERY:
        rows = [
            {"output": {"start": "LabelA", "type": "REL_TYPE", "end": "LabelB"}},
            {"output": {"start": "LabelA", "type": "REL_TYPE", "end": "LabelC"}},
        ]
    elif text == "SHOW CONSTRAINTS":
        rows = [{"name": "constraint_a"}]
    elif text == INDEX_QUERY:
        rows = [{"name": "index_a"}]
    else:
        raise AssertionError(f"Unexpected query: {text}")
    return MagicMock(records=[_record(row) for row in rows])


@pytest.fixture
def async_driver() -> MagicMock:
    driver = MagicMock(spec=neo4j.AsyncDriver)
    driver.execute_query = AsyncMock(side_effect=_schema_records)
    return driver


# ── query_database_async ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_query_database_async_passes_query_params_and_database() -> None:
    driver = MagicMock(spec=neo4j.AsyncDriver)
    driver.execute_query = AsyncMock(
        return_value=MagicMock(records=[_record({"a": 1}), _record({"a": 2})])
    )

    result = await query_database_async(
        driver=driver,
        query="MATCH (n) RETURN n.a AS a",
        params={"x": 1},
        database="mydb",
        timeout=5.0,
    )

    assert result == [{"a": 1}, {"a": 2}]
    args, kwargs = driver.execute_query.call_args
    assert isinstance(args[0], Query)
    assert args[0].text == "MATCH (n) RETURN n.a AS a"
    assert args[0].timeout == 5.0
    assert kwargs == {"database_": "mydb", "parameters_": {"x": 1}}


@pytest.mark.asyncio
async def test_query_database_async_sanitize_drops_long_lists() -> None:
    long_list = list(range(LIST_LIMIT + 1))
    driver = MagicMock(spec=neo4j.AsyncDriver)
    driver.execute_query = AsyncMock(
        return_value=MagicMock(
            records=[_record({"name": "n", "embedding": long_list, "short": [1, 2]})]
        )
    )

    sanitized = await query_database_async(driver=driver, query="Q", sanitize=True)
    assert sanitized == [{"name": "n", "short": [1, 2]}]

    raw = await query_database_async(driver=driver, query="Q", sanitize=False)
    assert raw[0]["embedding"] == long_list


# ── get_structured_schema_async ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_structured_schema_async_queries(async_driver: MagicMock) -> None:
    await get_structured_schema_async(async_driver, database="mydb", sample=50)

    calls = async_driver.execute_query.await_args_list
    assert [c.args[0].text for c in calls] == [
        NODE_PROPERTIES_QUERY,
        REL_PROPERTIES_QUERY,
        REL_QUERY,
        "SHOW CONSTRAINTS",
        INDEX_QUERY,
    ]
    assert all(c.kwargs["database_"] == "mydb" for c in calls)
    labels = EXCLUDED_LABELS + [BASE_ENTITY_LABEL, BASE_KG_BUILDER_LABEL]
    assert calls[0].kwargs["parameters_"] == {"EXCLUDED_LABELS": labels, "SAMPLE": 50}
    assert calls[1].kwargs["parameters_"] == {
        "EXCLUDED_LABELS": EXCLUDED_RELS,
        "SAMPLE": 50,
    }
    assert calls[2].kwargs["parameters_"] == {"EXCLUDED_LABELS": labels, "SAMPLE": 50}
    assert calls[3].kwargs["parameters_"] == {}
    assert calls[4].kwargs["parameters_"] == {}


@pytest.mark.asyncio
async def test_get_structured_schema_async_result(async_driver: MagicMock) -> None:
    result = await get_structured_schema_async(async_driver)

    assert result == {
        "node_props": {"LabelA": [{"property": "property_a", "type": "STRING"}]},
        "rel_props": {"REL_TYPE": [{"property": "rel_prop", "type": "STRING"}]},
        "relationships": [
            {"start": "LabelA", "type": "REL_TYPE", "end": "LabelB"},
            {"start": "LabelA", "type": "REL_TYPE", "end": "LabelC"},
        ],
        "metadata": {
            "constraint": [{"name": "constraint_a"}],
            "index": [{"name": "index_a"}],
        },
    }


@pytest.mark.asyncio
async def test_get_structured_schema_async_matches_sync() -> None:
    """The async schema must equal the sync one for the same query results."""
    async_driver = MagicMock(spec=neo4j.AsyncDriver)
    async_driver.execute_query = AsyncMock(side_effect=_schema_records)
    sync_driver = MagicMock(spec=neo4j.Driver)
    sync_driver.execute_query = MagicMock(side_effect=_schema_records)

    assert await get_structured_schema_async(async_driver) == get_structured_schema(
        sync_driver
    )
    assert await get_schema_async(async_driver) == get_schema(sync_driver)


@pytest.mark.asyncio
async def test_get_structured_schema_async_without_constraint_access(
    async_driver: MagicMock,
) -> None:
    def no_show_constraints(query: Query, **kwargs: Any) -> MagicMock:
        if query.text == "SHOW CONSTRAINTS":
            raise ClientError("Permission denied")
        return _schema_records(query, **kwargs)

    async_driver.execute_query.side_effect = no_show_constraints

    result = await get_structured_schema_async(async_driver)

    assert result["metadata"] == {"constraint": [], "index": []}
    assert "LabelA" in result["node_props"]


@pytest.mark.asyncio
async def test_get_structured_schema_async_enhanced_not_supported(
    async_driver: MagicMock,
) -> None:
    with pytest.raises(NotImplementedError):
        await get_structured_schema_async(async_driver, is_enhanced=True)
    async_driver.execute_query.assert_not_awaited()


# ── get_schema_async ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_schema_async_formatted(async_driver: MagicMock) -> None:
    result = await get_schema_async(async_driver)
    assert (
        result
        == """Node properties:
LabelA {property_a: STRING}
Relationship properties:
REL_TYPE {rel_prop: STRING}
The relationships:
(:LabelA)-[:REL_TYPE]->(:LabelB)
(:LabelA)-[:REL_TYPE]->(:LabelC)"""
    )


@pytest.mark.asyncio
async def test_get_schema_async_forwards_arguments() -> None:
    driver = MagicMock(spec=neo4j.AsyncDriver)
    structured = AsyncMock(
        return_value={
            "node_props": {},
            "rel_props": {},
            "relationships": [],
            "metadata": {"constraint": [], "index": []},
        }
    )
    with patch("neo4j_graphrag.schema.get_structured_schema_async", new=structured):
        await get_schema_async(
            driver, database="mydb", timeout=3.0, sanitize=True, sample=10
        )

    structured.assert_awaited_once_with(
        driver=driver,
        is_enhanced=False,
        database="mydb",
        timeout=3.0,
        sanitize=True,
        sample=10,
    )
