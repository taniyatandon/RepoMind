from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import hashlib
import math
import threading
import time
import uuid
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.config import settings
from app.database import get_db
from app.models.user import RevokedToken, User

password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding-window rate limiter for authentication endpoints."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_gc_at = 0.0

    def _prune_bucket(self, key: str, cutoff: float) -> deque[float]:
        bucket = self._buckets[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        return bucket

    def _maybe_gc(self, now: float, window_seconds: int) -> None:
        if now - self._last_gc_at < max(60, window_seconds):
            return
        self._last_gc_at = now
        cutoff = now - window_seconds
        stale_keys = [
            key
            for key, bucket in self._buckets.items()
            if not bucket or bucket[-1] <= cutoff
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)

    def check_and_record(self, checks: list[tuple[str, int, int]]) -> int | None:
        """
        Atomically verifies all (key, max_requests, window_seconds) rules.
        Returns retry_after seconds if blocked, or None when allowed (recording hits).
        """
        now = time.monotonic()
        with self._lock:
            max_retry_after = 0
            for key, max_requests, window_seconds in checks:
                if max_requests <= 0 or window_seconds <= 0:
                    continue
                bucket = self._prune_bucket(key, now - window_seconds)
                if len(bucket) >= max_requests:
                    wait_seconds = max(1, int(math.ceil(bucket[0] + window_seconds - now)))
                    if wait_seconds > max_retry_after:
                        max_retry_after = wait_seconds
            if max_retry_after > 0:
                return max_retry_after

            max_window = 60
            for key, max_requests, window_seconds in checks:
                if max_requests > 0 and window_seconds > 0:
                    self._buckets[key].append(now)
                    if window_seconds > max_window:
                        max_window = window_seconds
            self._maybe_gc(now, max_window)
            return None

    def clear_key(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)

    def clear_all(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._last_gc_at = 0.0


_auth_rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(request: Request) -> str:
    """Returns direct peer IP without trusting spoofable X-Forwarded-For / X-Real-IP headers."""
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if isinstance(host, str) and host.strip():
        return host.strip()
    return "unknown"


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def find_user_by_email(db: Session, email: str) -> User | None:
    normalized = normalize_email(email)
    if not normalized:
        return None
    return db.query(User).filter(func.lower(User.email) == normalized).first()


def _login_account_bucket_key(client_ip: str, email: str) -> str:
    return f"login:acct:{client_ip}:{normalize_email(email)}"


def enforce_login_rate_limit(request: Request, email: str) -> None:
    window = int(max(1, settings.AUTH_RATE_LIMIT_WINDOW_SECONDS))
    client_ip = get_client_ip(request)
    retry_after = _auth_rate_limiter.check_and_record([
        (f"login:ip:{client_ip}", int(settings.AUTH_LOGIN_RATE_LIMIT_PER_IP), window),
        (_login_account_bucket_key(client_ip, email), int(settings.AUTH_LOGIN_RATE_LIMIT_PER_ACCOUNT), window),
    ])
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def clear_login_account_rate_limit(request: Request, email: str) -> None:
    client_ip = get_client_ip(request)
    _auth_rate_limiter.clear_key(_login_account_bucket_key(client_ip, email))


def enforce_register_rate_limit(request: Request) -> None:
    window = int(max(1, settings.AUTH_RATE_LIMIT_WINDOW_SECONDS))
    client_ip = get_client_ip(request)
    retry_after = _auth_rate_limiter.check_and_record([
        (f"register:ip:{client_ip}", int(settings.AUTH_REGISTER_RATE_LIMIT_PER_IP), window),
    ])
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many registration attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def reset_auth_rate_limits() -> None:
    """Clears auth rate-limiter state cleanly (used by isolated test fixtures)."""
    _auth_rate_limiter.clear_all()


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return password_hash.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return password_hash.hash(password)

def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    now = datetime.now(timezone.utc)
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.setdefault("jti", uuid.uuid4().hex)
    to_encode.update({"exp": expire, "iat": now})
    encoded_jwt = jwt.encode(
        to_encode,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded_jwt


def _resolve_token_expiry(payload: dict) -> datetime:
    raw_exp = payload.get("exp")
    if isinstance(raw_exp, datetime):
        return raw_exp if raw_exp.tzinfo else raw_exp.replace(tzinfo=timezone.utc)
    if isinstance(raw_exp, (int, float)):
        return datetime.fromtimestamp(float(raw_exp), tz=timezone.utc)
    return datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)


def is_token_revoked(db: Session, *, token: str, jti: str | None = None) -> bool:
    digest = hash_token(token)
    filters = [RevokedToken.token_hash == digest]
    if isinstance(jti, str) and jti.strip():
        filters.append(RevokedToken.jti == jti.strip())
    return db.query(RevokedToken.id).filter(or_(*filters)).first() is not None


def revoke_access_token(
    db: Session,
    *,
    token: str,
    payload: dict,
    user_id: int | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    digest = hash_token(token)
    raw_jti = payload.get("jti")
    jti = raw_jti.strip() if isinstance(raw_jti, str) and raw_jti.strip() else None
    expires_at = _resolve_token_expiry(payload)

    # Opportunistically clean up expired revocation entries
    db.query(RevokedToken).filter(RevokedToken.expires_at < now).delete(synchronize_session=False)

    if is_token_revoked(db, token=token, jti=jti):
        db.commit()
        return

    revoked = RevokedToken(
        jti=jti,
        token_hash=digest,
        user_id=user_id,
        expires_at=expires_at,
        revoked_at=now,
    )
    db.add(revoked)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()


def decode_access_token(token: str, db: Session | None = None) -> dict:
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except jwt.PyJWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Could not validate credentials: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if db is not None and is_token_revoked(db, token=token, jti=payload.get("jti")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload

def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
        email: str | None = payload.get("sub")
        if email is None:
            raise credentials_exception
    except jwt.PyJWTError:
        raise credentials_exception

    if is_token_revoked(db, token=token, jti=payload.get("jti")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = find_user_by_email(db, email)
    if user is None:
        raise credentials_exception
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account",
        )
    return user
