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

from typing import Iterator, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import neo4j
import pytest

from neo4j_graphrag.exceptions import (
    EmbeddingRequiredError,
    RetrieverInitializationError,
    SearchQueryParseError,
    SearchValidationError,
)
from neo4j_graphrag.retrievers import AsyncHybridCypherRetriever, AsyncHybridRetriever
from neo4j_graphrag.types import RetrieverResult, RetrieverResultItem

_SUPPORTS_SEARCH = "neo4j_graphrag.retrievers.async_hybrid.supports_search_clause_async"
_LUCENE_ERROR = (
    "Failed to invoke procedure `db.index.fulltext.queryNodes`: "
    "org.apache.lucene.queryparser.classic.ParseException: bad query"
)


@pytest.fixture
def async_driver() -> MagicMock:
    driver = MagicMock(spec=neo4j.AsyncDriver)
    driver.execute_query = AsyncMock(return_value=MagicMock(records=[]))
    return driver


@pytest.fixture
def embedder() -> MagicMock:
    mock = MagicMock()
    mock.embed_query = MagicMock(return_value=[0.1, 0.2, 0.3])
    return mock


@pytest.fixture
def no_search_clause() -> Iterator[AsyncMock]:
    with patch(_SUPPORTS_SEARCH, new=AsyncMock(return_value=False)) as mock:
        yield mock


@pytest.fixture
def search_clause() -> Iterator[AsyncMock]:
    with patch(_SUPPORTS_SEARCH, new=AsyncMock(return_value=True)) as mock:
        yield mock


def _make_hybrid(
    async_driver: MagicMock,
    embedder: Optional[MagicMock] = None,
    return_properties: Optional[list[str]] = None,
) -> AsyncHybridRetriever:
    retriever = AsyncHybridRetriever(
        driver=async_driver,
        vector_index_name="vector-index",
        fulltext_index_name="fulltext-index",
        embedder=embedder,
        return_properties=return_properties,
        neo4j_database="mydb",
    )
    retriever._node_label = "Document"
    retriever._embedding_node_property = "embedding"
    retriever._embedding_dimension = 3
    return retriever


def _make_hybrid_cypher(
    async_driver: MagicMock, embedder: Optional[MagicMock] = None
) -> AsyncHybridCypherRetriever:
    retriever = AsyncHybridCypherRetriever(
        driver=async_driver,
        vector_index_name="vector-index",
        fulltext_index_name="fulltext-index",
        retrieval_query="RETURN node.title AS title, score",
        embedder=embedder,
    )
    retriever._node_label = "Document"
    retriever._embedding_node_property = "embedding"
    retriever._embedding_dimension = 3
    return retriever


def _sent_query_and_params(async_driver: MagicMock) -> tuple[str, dict[str, object]]:
    args, _ = async_driver.execute_query.call_args
    return args[0], args[1]


# ── AsyncHybridRetriever: init ─────────────────────────────────────────────────


def test_async_hybrid_retriever_invalid_driver() -> None:
    with pytest.raises(RetrieverInitializationError):
        AsyncHybridRetriever(
            driver="not-a-driver",  # type: ignore[arg-type]
            vector_index_name="vector-index",
            fulltext_index_name="fulltext-index",
        )


def test_async_hybrid_retriever_rejects_sync_driver() -> None:
    with pytest.raises(RetrieverInitializationError):
        AsyncHybridRetriever(
            driver=MagicMock(spec=neo4j.Driver),
            vector_index_name="vector-index",
            fulltext_index_name="fulltext-index",
        )


def test_async_hybrid_retriever_init_ok(async_driver: MagicMock) -> None:
    retriever = AsyncHybridRetriever(
        driver=async_driver,
        vector_index_name="vector-index",
        fulltext_index_name="fulltext-index",
        neo4j_database="mydb",
    )
    assert retriever.vector_index_name == "vector-index"
    assert retriever.fulltext_index_name == "fulltext-index"
    assert retriever.neo4j_database == "mydb"
    assert retriever.embedder is None


@pytest.mark.asyncio
async def test_async_hybrid_retriever_async_init(async_driver: MagicMock) -> None:
    record = {
        "labels": ["Document"],
        "properties": ["embedding"],
        "dimensions": 3,
        "filterable_properties": [],
    }
    async_driver.execute_query.return_value = MagicMock(records=[record])
    retriever = AsyncHybridRetriever(
        driver=async_driver,
        vector_index_name="vector-index",
        fulltext_index_name="fulltext-index",
    )

    assert await retriever.async_init() is retriever
    assert retriever._node_label == "Document"
    assert retriever._embedding_node_property == "embedding"


# ── AsyncHybridRetriever: search ───────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_search_with_vector(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)

    result = await retriever.search(
        query_text="what is graphrag", query_vector=[0.1, 0.2, 0.3], top_k=2
    )

    assert isinstance(result, RetrieverResult)
    assert result.metadata == {
        "query_vector": [0.1, 0.2, 0.3],
        "__retriever": "AsyncHybridRetriever",
    }
    query, params = _sent_query_and_params(async_driver)
    assert "db.index.vector.queryNodes" in query
    assert "db.index.fulltext.queryNodes" in query
    assert params["vector_index_name"] == "vector-index"
    assert params["fulltext_index_name"] == "fulltext-index"
    assert params["top_k"] == 2
    assert "ranker" not in params
    _, kwargs = async_driver.execute_query.call_args
    assert kwargs["database_"] == "mydb"
    assert kwargs["routing_"] == neo4j.RoutingControl.READ


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_search_embeds_text(
    async_driver: MagicMock, embedder: MagicMock
) -> None:
    retriever = _make_hybrid(async_driver, embedder=embedder)

    await retriever.search(query_text="what is graphrag")

    embedder.embed_query.assert_called_once_with("what is graphrag")
    _, params = _sent_query_and_params(async_driver)
    assert params["query_vector"] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_search_no_embedder_raises(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)
    with pytest.raises(EmbeddingRequiredError):
        await retriever.search(query_text="what is graphrag")
    async_driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_hybrid_retriever_search_invalid_args(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)
    with pytest.raises(SearchValidationError):
        await retriever.search(query_text="q", query_vector=[0.1], top_k=-1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_search_linear_ranker(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)

    await retriever.search(
        query_text="q", query_vector=[0.1, 0.2, 0.3], ranker="linear", alpha=0.7
    )

    query, params = _sent_query_and_params(async_driver)
    assert "$alpha" in query
    assert params["alpha"] == 0.7
    assert "ranker" not in params


@pytest.mark.asyncio
@pytest.mark.usefixtures("search_clause")
@pytest.mark.parametrize(
    "ranker_kwargs",
    [{}, {"ranker": "linear", "alpha": 0.5}],
    ids=["naive", "linear"],
)
async def test_async_hybrid_retriever_uses_search_clause(
    async_driver: MagicMock, ranker_kwargs: dict[str, object]
) -> None:
    retriever = _make_hybrid(async_driver)

    await retriever.search(
        query_text="q",
        query_vector=[0.1, 0.2, 0.3],
        **ranker_kwargs,
    )

    query, _ = _sent_query_and_params(async_driver)
    assert "SEARCH node IN (VECTOR INDEX `vector-index`" in query
    # The embedding property is nulled out of the returned node.
    assert "`embedding`: null" in query


@pytest.mark.asyncio
@pytest.mark.usefixtures("search_clause")
async def test_async_hybrid_retriever_search_clause_needs_node_label(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)
    retriever._node_label = None

    await retriever.search(query_text="q", query_vector=[0.1, 0.2, 0.3])

    query, _ = _sent_query_and_params(async_driver)
    assert "SEARCH node IN" not in query
    assert "db.index.vector.queryNodes" in query


@pytest.mark.asyncio
@pytest.mark.usefixtures("search_clause")
async def test_async_hybrid_retriever_search_clause_return_properties(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver, return_properties=["title"])

    await retriever.search(query_text="q", query_vector=[0.1, 0.2, 0.3])

    query, _ = _sent_query_and_params(async_driver)
    assert "SEARCH node IN" in query
    assert ".title" in query


@pytest.mark.asyncio
@pytest.mark.usefixtures("search_clause")
async def test_async_hybrid_retriever_search_clause_no_embedding_property(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid(async_driver)
    retriever._embedding_node_property = None

    await retriever.search(query_text="q", query_vector=[0.1, 0.2, 0.3])

    query, _ = _sent_query_and_params(async_driver)
    assert "SEARCH node IN" in query
    assert "RETURN node, labels(node) AS nodeLabels" in query


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_lucene_error(async_driver: MagicMock) -> None:
    async_driver.execute_query.side_effect = neo4j.exceptions.ClientError(_LUCENE_ERROR)
    retriever = _make_hybrid(async_driver)

    with pytest.raises(SearchQueryParseError):
        await retriever.search(query_text="AND OR", query_vector=[0.1, 0.2, 0.3])


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_retriever_other_client_error_reraised(
    async_driver: MagicMock,
) -> None:
    async_driver.execute_query.side_effect = neo4j.exceptions.ClientError("boom")
    retriever = _make_hybrid(async_driver)

    with pytest.raises(neo4j.exceptions.ClientError):
        await retriever.search(query_text="q", query_vector=[0.1, 0.2, 0.3])


def test_async_hybrid_retriever_default_formatter(async_driver: MagicMock) -> None:
    retriever = _make_hybrid(async_driver)
    record = neo4j.Record({"node": "test-node", "score": 0.8})

    item = retriever.default_record_formatter(record)

    assert isinstance(item, RetrieverResultItem)
    assert item.content == "test-node"
    assert item.metadata == {"score": 0.8}


# ── AsyncHybridCypherRetriever ─────────────────────────────────────────────────


def test_async_hybrid_cypher_retriever_invalid_driver() -> None:
    with pytest.raises(RetrieverInitializationError):
        AsyncHybridCypherRetriever(
            driver="not-a-driver",  # type: ignore[arg-type]
            vector_index_name="vector-index",
            fulltext_index_name="fulltext-index",
            retrieval_query="RETURN node",
        )


def test_async_hybrid_cypher_retriever_init_ok(async_driver: MagicMock) -> None:
    retriever = _make_hybrid_cypher(async_driver)
    assert retriever.retrieval_query == "RETURN node.title AS title, score"


@pytest.mark.asyncio
async def test_async_hybrid_cypher_retriever_async_init(
    async_driver: MagicMock,
) -> None:
    record = {
        "labels": ["Document"],
        "properties": ["embedding"],
        "dimensions": 3,
        "filterable_properties": [],
    }
    async_driver.execute_query.return_value = MagicMock(records=[record])
    retriever = AsyncHybridCypherRetriever(
        driver=async_driver,
        vector_index_name="vector-index",
        fulltext_index_name="fulltext-index",
        retrieval_query="RETURN node",
    )

    assert await retriever.async_init() is retriever
    assert retriever._node_label == "Document"


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_cypher_retriever_search(
    async_driver: MagicMock, embedder: MagicMock
) -> None:
    retriever = _make_hybrid_cypher(async_driver, embedder=embedder)

    result = await retriever.search(
        query_text="q",
        query_params={"param": "value", "top_k": 99},
        ranker="linear",
        alpha=0.3,
    )

    assert isinstance(result, RetrieverResult)
    embedder.embed_query.assert_called_once_with("q")
    query, params = _sent_query_and_params(async_driver)
    assert "db.index.vector.queryNodes" in query
    assert query.rstrip().endswith("RETURN node.title AS title, score")
    assert params["param"] == "value"
    # query_params must not override the retriever's own parameters.
    assert params["top_k"] == 5
    assert "query_params" not in params
    assert "ranker" not in params


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_cypher_retriever_no_embedder_raises(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid_cypher(async_driver)
    with pytest.raises(EmbeddingRequiredError):
        await retriever.search(query_text="q")


@pytest.mark.asyncio
async def test_async_hybrid_cypher_retriever_invalid_args(
    async_driver: MagicMock,
) -> None:
    retriever = _make_hybrid_cypher(async_driver)
    with pytest.raises(SearchValidationError):
        await retriever.search(query_text="q", query_vector=[0.1], top_k=-1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("search_clause")
@pytest.mark.parametrize(
    "ranker_kwargs",
    [{}, {"ranker": "linear", "alpha": 0.5}],
    ids=["naive", "linear"],
)
async def test_async_hybrid_cypher_retriever_uses_search_clause(
    async_driver: MagicMock, ranker_kwargs: dict[str, object]
) -> None:
    retriever = _make_hybrid_cypher(async_driver)

    await retriever.search(
        query_text="q",
        query_vector=[0.1, 0.2, 0.3],
        **ranker_kwargs,
    )

    query, _ = _sent_query_and_params(async_driver)
    assert "SEARCH node IN (VECTOR INDEX `vector-index`" in query
    assert query.rstrip().endswith("RETURN node.title AS title, score")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_cypher_retriever_lucene_error(
    async_driver: MagicMock,
) -> None:
    async_driver.execute_query.side_effect = neo4j.exceptions.ClientError(_LUCENE_ERROR)
    retriever = _make_hybrid_cypher(async_driver)

    with pytest.raises(SearchQueryParseError):
        await retriever.search(query_text="AND OR", query_vector=[0.1, 0.2, 0.3])


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_search_clause")
async def test_async_hybrid_cypher_retriever_other_client_error_reraised(
    async_driver: MagicMock,
) -> None:
    async_driver.execute_query.side_effect = neo4j.exceptions.ClientError("boom")
    retriever = _make_hybrid_cypher(async_driver)

    with pytest.raises(neo4j.exceptions.ClientError):
        await retriever.search(query_text="q", query_vector=[0.1, 0.2, 0.3])
