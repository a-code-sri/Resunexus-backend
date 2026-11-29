from fastapi import (
    Depends,
    HTTPException
)

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from database_service.authentication.auth import verify_token

from session_service.session_manager import sessions

security = HTTPBearer()


async def get_current_user(

    credentials: HTTPAuthorizationCredentials = Depends(
        security
    )

):

    payload = verify_token(
        credentials.credentials
    )

    if payload is None:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token."
        )

    return payload


async def get_user_session(user = Depends(get_current_user)):
    """The calling user's OWN session (never shared with another user)."""

    return await sessions.get(user["sub"], user.get("email", ""))