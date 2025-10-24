import logging
from sqlalchemy.orm import Session
from app.db.models import TokenUsage

logger = logging.getLogger(__name__)

def store_token_usage(
    db: Session,
    client_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    model: str
) -> TokenUsage:
    """
    Store token usage information in the database.
    
    Args:
        db: Database session
        client_id: Client identifier
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens
        model: LLM model used
        
    Returns:
        TokenUsage: Created token usage record
    """
    try:
        token_usage = TokenUsage(
            client_id=client_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model
        )
        
        db.add(token_usage)
        db.commit()
        db.refresh(token_usage)
        
        logger.debug(f"Stored token usage for client {client_id}: {prompt_tokens + completion_tokens} tokens")
        return token_usage
        
    except Exception as e:
        logger.error(f"Failed to store token usage: {e}")
        db.rollback()
        raise
