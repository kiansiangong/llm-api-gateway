from sqlalchemy import Boolean, Column, Integer, String, DateTime, func
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class TokenUsage(Base):
    __tablename__ = 'token_usage'

    id = Column(Integer, primary_key=True, index=True)
    client_id = Column(String, index=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    model = Column(String)