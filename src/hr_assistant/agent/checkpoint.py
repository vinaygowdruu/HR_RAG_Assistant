"""LangGraph checkpointer factory: SQLite for local/MVP, Postgres for production."""

from __future__ import annotations

import atexit
import sqlite3
from pathlib import Path


def make_checkpointer(url: str):
    if url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = url.split("///", 1)[-1]
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    if url.startswith("postgres"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        conninfo = url.replace("postgresql+psycopg://", "postgresql://")
        pool = ConnectionPool(  # closed at interpreter exit
            conninfo,
            max_size=10,
            open=True,
            kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        )
        atexit.register(pool.close)
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    if url == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    raise ValueError(f"unsupported checkpoint url: {url}")
