"""Administrator API key authentication dependency."""

import secrets

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings


def require_admin_api_key(
    x_admin_api_key: str | None = Header(default=None, alias="X-Admin-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Validate X-Admin-API-Key against configured ADMIN_API_KEY (fail closed)."""
    expected_key = settings.ADMIN_API_KEY.strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access is disabled because ADMIN_API_KEY is not configured.",
        )
    if not x_admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Admin-API-Key header.",
        )
    if not secrets.compare_digest(x_admin_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid administrator API key.",
        )
