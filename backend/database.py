import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

load_dotenv()  # reads .env so DATABASE_URL is available if set there

# If DATABASE_URL is set (e.g. a Neon/Supabase Postgres connection string in production),
# use that. Otherwise fall back to a local SQLite file - handy for quick local testing
# without needing a real Postgres instance running.
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./placement_prep.db")

# Some hosts (e.g. Render, Heroku-style providers) hand out URLs starting with
# "postgres://", but SQLAlchemy's newer versions require "postgresql://" - normalize it.
if SQLALCHEMY_DATABASE_URL.startswith("postgres://"):
    SQLALCHEMY_DATABASE_URL = SQLALCHEMY_DATABASE_URL.replace("postgres://", "postgresql://", 1)

# connect_args is only needed for SQLite (allows multiple threads to share one connection).
# Postgres doesn't need or accept this argument.
connect_args = {"check_same_thread": False} if SQLALCHEMY_DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
    pool_recycle=300
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


# Dependency used in FastAPI routes to get a DB session per request
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()