import os
from sqlalchemy import create_engine
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def get_engine():
    """Retorna uma engine do SQLAlchemy para uso com o pandas."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL não configurada no ambiente ou no .env")
    return create_engine(database_url)

def get_raw_connection():
    """Retorna uma conexão bruta psycopg2 para uso com comandos COPY."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL não configurada no ambiente ou no .env")
    return psycopg2.connect(database_url)
