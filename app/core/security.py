"""
Security module for LLM API Gateway.

This module handles JWT token validation, authentication,
and other security-related functionality.
"""

import base64
import json
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class JWTDecodeError(Exception):
    """Custom exception for JWT decoding errors."""
    pass


class JWTValidationError(Exception):
    """Custom exception for JWT validation errors."""
    pass


def decode_jwt_payload(jwt_token: str) -> Optional[Dict[str, Any]]:
    """
    Decodes the payload of a JSON Web Token (JWT) without verifying the signature.

    This function extracts and decodes the payload portion of a JWT token,
    which contains claims like 'client_id' and 'tenant_id'. Note that this
    function does NOT verify the token signature - it only decodes the payload.

    Args:
        jwt_token: The full JWT string (Header.Payload.Signature)

    Returns:
        Dict containing the payload claims, or None if decoding fails

    Raises:
        JWTDecodeError: If the token format is invalid
        JWTValidationError: If the payload cannot be parsed
    """
    logger.debug("Attempting to decode JWT payload")
    
    try:
        # Validate token format
        if not jwt_token or not isinstance(jwt_token, str):
            raise JWTDecodeError("Token must be a non-empty string")
        
        # Split the token into its three parts: Header, Payload, Signature
        token_parts = jwt_token.split(".")
        if len(token_parts) != 3:
            raise JWTDecodeError(
                f"Invalid JWT format: expected 3 parts separated by '.', got {len(token_parts)}"
            )
        
        _, payload_encoded, _ = token_parts
        
        # Base64 URL decoding requires proper padding
        # JWTs use Base64URL, which often omits trailing '=' padding
        missing_padding = len(payload_encoded) % 4
        if missing_padding:
            payload_encoded += "=" * (4 - missing_padding)

        # Decode the Base64 URL string into bytes
        try:
            payload_decoded_bytes = base64.urlsafe_b64decode(payload_encoded)
        except Exception as e:
            raise JWTDecodeError(f"Failed to decode base64 payload: {e}")

        # Decode the bytes to a UTF-8 string and parse as JSON
        try:
            payload_decoded_str = payload_decoded_bytes.decode("utf-8")
            payload = json.loads(payload_decoded_str)
        except UnicodeDecodeError as e:
            raise JWTValidationError(f"Failed to decode payload as UTF-8: {e}")
        except json.JSONDecodeError as e:
            raise JWTValidationError(f"Failed to parse payload as JSON: {e}")

        logger.debug("Successfully decoded JWT payload")
        return payload

    except (JWTDecodeError, JWTValidationError) as e:
        logger.warning(f"JWT decoding failed: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error during JWT decoding: {e}")
        return None


def validate_jwt_payload(payload: Dict[str, Any]) -> bool:
    """
    Validate that a JWT payload contains required claims.
    
    Args:
        payload: The decoded JWT payload
        
    Returns:
        bool: True if payload is valid, False otherwise
    """
    if not isinstance(payload, dict):
        logger.warning("JWT payload is not a dictionary")
        return False
    
    # Check for required claims
    required_claims = ["client_id"]
    missing_claims = [claim for claim in required_claims if claim not in payload]
    
    if missing_claims:
        logger.warning(f"JWT payload missing required claims: {missing_claims}")
        return False
    
    # Validate client_id is not empty
    if not payload.get("client_id"):
        logger.warning("JWT payload contains empty client_id")
        return False
    
    logger.debug("JWT payload validation successful")
    return True


def extract_client_id(jwt_token: str) -> Optional[str]:
    """
    Extract and validate client_id from a JWT token.
    
    Args:
        jwt_token: The full JWT string
        
    Returns:
        str: The client_id if valid, None otherwise
    """
    payload = decode_jwt_payload(jwt_token)
    if not payload or not validate_jwt_payload(payload):
        return None
    
    return payload.get("client_id")
