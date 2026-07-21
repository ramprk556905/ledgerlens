"""Unit tests for the fixed-window rate limiter and API-key matching."""

from app.middleware.rate_limit import FixedWindowRateLimiter
from app.security.api_key import _matches_any


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_up_to_limit() -> None:
    clock = _Clock()
    limiter = FixedWindowRateLimiter(3, 60, clock=clock)
    results = [limiter.check("ip:1") for _ in range(3)]
    assert all(r.allowed for r in results)
    assert [r.remaining for r in results] == [2, 1, 0]


def test_rejects_over_limit() -> None:
    clock = _Clock()
    limiter = FixedWindowRateLimiter(2, 60, clock=clock)
    limiter.check("ip:1")
    limiter.check("ip:1")
    result = limiter.check("ip:1")
    assert result.allowed is False
    assert result.remaining == 0


def test_window_resets_after_expiry() -> None:
    clock = _Clock()
    limiter = FixedWindowRateLimiter(1, 60, clock=clock)
    assert limiter.check("ip:1").allowed is True
    assert limiter.check("ip:1").allowed is False
    clock.now += 61
    assert limiter.check("ip:1").allowed is True


def test_separate_keys_have_independent_buckets() -> None:
    clock = _Clock()
    limiter = FixedWindowRateLimiter(1, 60, clock=clock)
    assert limiter.check("ip:1").allowed is True
    assert limiter.check("ip:2").allowed is True


def test_reset_is_window_end() -> None:
    clock = _Clock()
    limiter = FixedWindowRateLimiter(5, 60, clock=clock)
    result = limiter.check("ip:1")
    assert result.reset == 1060.0


def test_api_key_matching_constant_time_helper() -> None:
    keys = frozenset({"alpha", "beta"})
    assert _matches_any("beta", keys) is True
    assert _matches_any("gamma", keys) is False
    assert _matches_any("alpha", frozenset()) is False
