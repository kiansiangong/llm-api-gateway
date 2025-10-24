"""
Database module for LLM API Gateway.

This module handles database connections, session management,
and provides utilities for database operations.
"""

import logging
from contextlib import contextmanager
from typing import Generator

import psycopg2
from psycopg2 import pool
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from app.core.config import settings

logger = logging.getLogger(__name__)

# Connection pool for psycopg2
_connection_pool = None


def get_connection():
    """
    Get a database connection from the connection pool.
    
    Returns:
        psycopg2.connection: Database connection
    """
    global _connection_pool
    
    if _connection_pool is None:
        try:
            _connection_pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=1,
                maxconn=20,
                dbname=settings.SQL_DB,
                user=settings.SQL_USERNAME,
                password=settings.SQL_PASSWORD,
                host=settings.DB_HOST,
                port=settings.DB_PORT,
            )
            logger.info("Database connection pool created successfully")
        except Exception as e:
            logger.error(f"Failed to create database connection pool: {e}")
            raise
    
    return _connection_pool.getconn()


def return_connection(conn):
    """
    Return a database connection to the pool.
    
    Args:
        conn: Database connection to return
    """
    global _connection_pool
    if _connection_pool:
        _connection_pool.putconn(conn)


# Create SQLAlchemy engine with connection pooling
engine = create_engine(
    "postgresql+psycopg2://",
    creator=get_connection,
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=False
)

# Configure connection pool events
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    """Set connection-level parameters."""
    with dbapi_connection.cursor() as cursor:
        cursor.execute("SET timezone TO 'UTC'")


@event.listens_for(engine, "checkout")
def receive_checkout(dbapi_connection, connection_record, connection_proxy):
    """Log when a connection is checked out from the pool."""
    logger.debug("Database connection checked out")


@event.listens_for(engine, "checkin")
def receive_checkin(dbapi_connection, connection_record):
    """Log when a connection is checked in to the pool."""
    logger.debug("Database connection checked in")


# Create session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Provides automatic session management with proper cleanup.
    
    Yields:
        Session: SQLAlchemy database session
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception as e:
        logger.error(f"Database session error: {e}")
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """
    Dependency for FastAPI to get database sessions.
    
    Yields:
        Session: SQLAlchemy database session
    """
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_connection() -> bool:
    """
    Test database connection.
    
    Returns:
        bool: True if connection is successful, False otherwise
    """
    try:
        with get_db_session() as session:
            session.execute("SELECT 1")
            logger.info("Database connection test successful")
            return True
    except Exception as e:
        logger.error(f"Database connection test failed: {e}")
        return False


def close_connections():
    """Close all database connections and cleanup resources."""
    global _connection_pool
    
    if _connection_pool:
        _connection_pool.closeall()
        _connection_pool = None
        logger.info("Database connection pool closed")
    
    engine.dispose()
    logger.info("SQLAlchemy engine disposed")
