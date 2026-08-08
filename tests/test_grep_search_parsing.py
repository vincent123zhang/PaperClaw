from __future__ import annotations

import pytest

from src.tools.grep_search import GrepSearchTool


@pytest.fixture
def grep_tool(tmp_path):
    return GrepSearchTool(
        data_root=tmp_path,
        default_corpus_path="corpus.tsv",
        fulltext_snippet_enabled=False,
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            "p-3\tThree-column title\tThree-column abstract",
            {
                "paper_id": "p-3",
                "score": "",
                "title": "Three-column title",
                "abstract": "Three-column abstract",
                "full_text": "",
            },
        ),
        (
            "p-4\tFour-column title\tFour-column abstract\tFour-column full text",
            {
                "paper_id": "p-4",
                "score": "",
                "title": "Four-column title",
                "abstract": "Four-column abstract",
                "full_text": "Four-column full text",
            },
        ),
        (
            "p-4s\t0.875\tScored title\tScored abstract",
            {
                "paper_id": "p-4s",
                "score": "0.875",
                "title": "Scored title",
                "abstract": "Scored abstract",
                "full_text": "",
            },
        ),
        (
            "p-5\t0.991\tFive-column title\tFive-column abstract\tFive-column full text",
            {
                "paper_id": "p-5",
                "score": "0.991",
                "title": "Five-column title",
                "abstract": "Five-column abstract",
                "full_text": "Five-column full text",
            },
        ),
    ],
    ids=["base-3-columns", "base-4-columns", "sidecar-4-columns", "sidecar-5-columns"],
)
def test_parse_supported_tsv_schemas(grep_tool, row, expected):
    assert grep_tool._parse_paper_row(row) == expected


@pytest.mark.parametrize(
    "row",
    [
        "paper_id\ttitle\tabstract",
        "paper_id\tscore\ttitle\tabstract\tfull_text",
        "missing-fields\ttitle-only",
    ],
)
def test_parse_ignores_headers_and_incomplete_rows(grep_tool, row):
    assert grep_tool._parse_paper_row(row)["paper_id"] == ""
