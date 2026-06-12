"""
quantmuse/data_service/storage/cache_manager.py
===============================================
Cache manager for trading system data. Supports Redis with transparent in-memory fallback.

Author : Kiran
Project: QuantMuse
"""

import redis
import json
import pickle
import time
from typing import Any, Optional, Union
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class _InMemoryBackend:
    """Simple dict store that honors TTL/expiry semantics."""
    
    def __init__(self) -> None:
        # value store: key -> (value, expiry_epoch | None)
        self._store: dict[str, tuple[Any, Optional[float]]] = {}

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        expiry = (time.monotonic() + ttl) if ttl and ttl > 0 else None
        self._store[key] = (value, expiry)

    def get(self, key: str) -> Optional[Any]:
        if key not in self._store:
            return None
        value, expiry = self._store[key]
        if expiry is not None and time.monotonic() > expiry:
            del self._store[key]
            return None
        return value

    def delete(self, key: str) -> bool:
        if key in self._store:
            del self._store[key]
            return True
        return False

    def exists(self, key: str) -> bool:
        if key not in self._store:
            return False
        _, expiry = self._store[key]
        if expiry is not None and time.monotonic() > expiry:
            del self._store[key]
            return False
        return True

    def expire(self, key: str, seconds: int) -> bool:
        if key not in self._store:
            return False
        value, _ = self._store[key]
        self.set(key, value, ttl=seconds)
        return True

    def clear(self) -> None:
        self._store.clear()


class CacheManager:
    """Redis cache manager with fallback to in-memory dictionary."""
    
    def __init__(self, host: str = 'localhost', port: int = 6379, 
                 db: int = 0, password: Optional[str] = None,
                 socket_timeout: float = 1.0):
        self.logger = logging.getLogger(__name__)
        self.using_redis = False
        
        try:
            self.redis_client = redis.Redis(
                host=host, 
                port=port, 
                db=db, 
                password=password,
                socket_timeout=socket_timeout,
                decode_responses=False  # Keep binary format for pickle/json
            )
            # Ping to test connectivity
            self.redis_client.ping()
            self.using_redis = True
            self.logger.info(f"Connected to Redis cache at {host}:{port} db={db}")
        except Exception as e:
            self.logger.warning(f"Redis not available ({str(e)}). Using in-memory fallback cache.")
            self._in_memory_backend = _InMemoryBackend()

    def set(self, key: str, value: Any, expire: Optional[int] = None) -> bool:
        """Set cache value"""
        try:
            if self.using_redis:
                if isinstance(value, (dict, list)):
                    serialized_value = json.dumps(value, default=str).encode('utf-8')
                else:
                    serialized_value = pickle.dumps(value)
                
                self.redis_client.set(key, serialized_value, ex=expire)
                self.logger.debug(f"Cache set (Redis): {key}")
            else:
                self._in_memory_backend.set(key, value, ttl=expire)
                self.logger.debug(f"Cache set (In-Memory): {key}")
            return True
        except Exception as e:
            self.logger.error(f"Cache set error: {e}")
            return False
    
    def get(self, key: str) -> Optional[Any]:
        """Get cache value"""
        try:
            if self.using_redis:
                value = self.redis_client.get(key)
                if value is None:
                    return None
                
                # Try JSON deserialization first
                try:
                    return json.loads(value.decode('utf-8'))
                except Exception:
                    # If JSON fails, try pickle
                    try:
                        return pickle.loads(value)
                    except Exception:
                        return value
            else:
                return self._in_memory_backend.get(key)
        except Exception as e:
            self.logger.error(f"Cache get error: {e}")
            return None
    
    def delete(self, key: str) -> bool:
        """Delete cache key"""
        try:
            if self.using_redis:
                result = self.redis_client.delete(key)
                self.logger.debug(f"Cache deleted (Redis): {key}")
                return result > 0
            else:
                result = self._in_memory_backend.delete(key)
                self.logger.debug(f"Cache deleted (In-Memory): {key}")
                return result
        except Exception as e:
            self.logger.error(f"Cache delete error: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists"""
        try:
            if self.using_redis:
                return self.redis_client.exists(key) > 0
            else:
                return self._in_memory_backend.exists(key)
        except Exception as e:
            self.logger.error(f"Cache exists error: {e}")
            return False
    
    def expire(self, key: str, seconds: int) -> bool:
        """Set expiration time for key"""
        try:
            if self.using_redis:
                return bool(self.redis_client.expire(key, seconds))
            else:
                return self._in_memory_backend.expire(key, seconds)
        except Exception as e:
            self.logger.error(f"Cache expire error: {e}")
            return False
    
    def get_market_data_key(self, symbol: str, interval: str, limit: int = 100) -> str:
        """Generate cache key for market data"""
        return f"market_data:{symbol}:{interval}:{limit}"
    
    def get_technical_indicators_key(self, symbol: str, interval: str) -> str:
        """Generate cache key for technical indicators"""
        return f"indicators:{symbol}:{interval}"
    
    def get_strategy_signals_key(self, strategy_name: str, symbol: str) -> str:
        """Generate cache key for strategy signals"""
        return f"signals:{strategy_name}:{symbol}"
    
    def clear_all(self) -> bool:
        """Clear all cache"""
        try:
            if self.using_redis:
                self.redis_client.flushdb()
                self.logger.info("All Redis cache cleared")
            else:
                self._in_memory_backend.clear()
                self.logger.info("All In-Memory cache cleared")
            return True
        except Exception as e:
            self.logger.error(f"Cache clear error: {e}")
            return False

    def close(self) -> None:
        """Release connections"""
        pass

# ---------------------------------------------------------------------------
# Module-level singleton (optional convenience)
# ---------------------------------------------------------------------------

_default_cache: Optional[CacheManager] = None

def get_cache() -> CacheManager:
    """Return (and lazily create) the module-level default CacheManager."""
    global _default_cache
    if _default_cache is None:
        _default_cache = CacheManager()
    return _default_cache
