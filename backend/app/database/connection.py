"""SQLAlchemy database engine, session management, and initialization."""

from collections.abc import Generator
from pathlib import Path

from fastapi import HTTPException, Request, status
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy ORM models."""


def normalize_database_url(database_url: str) -> str:
    """Resolve relative SQLite paths against backend/ so CWD does not matter."""
    prefix = "sqlite:///./"
    if database_url.startswith(prefix):
        rel_path = database_url[len(prefix) :]
        abs_path = (BACKEND_DIR / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    if database_url.startswith("sqlite:///") and database_url != "sqlite:///:memory:":
        raw_path = Path(database_url[len("sqlite:///") :])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
    return database_url


def build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine compatible with SQLite and PostgreSQL."""
    resolved_url = normalize_database_url(database_url)
    connect_args = {"check_same_thread": False} if resolved_url.startswith("sqlite") else {}
    return create_engine(resolved_url, connect_args=connect_args, future=True)


def init_db(engine: Engine) -> sessionmaker[Session]:
    """Create tables if they do not exist (non-destructive) and return session factory."""
    # Ensure models are imported before metadata.create_all
    from app.models import prediction  # noqa: F401

    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db_session(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a managed SQLAlchemy session."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database session factory is not initialized.",
        )
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
