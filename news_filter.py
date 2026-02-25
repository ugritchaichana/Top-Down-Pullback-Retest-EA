"""
News Filter module — Forex Factory Economic Calendar Integration.
Fetches High Impact news events and enforces trading blackout windows
around USD, EUR, GBP events.
"""

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import requests

from config import NewsConfig
from logger import log_news_event, log_system


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class NewsEvent:
    """A single economic calendar event."""
    title: str
    country: str         # currency code: USD, EUR, GBP, etc.
    date_str: str        # original date string
    impact: str          # "High", "Medium", "Low", "Holiday"
    event_time: Optional[datetime] = None  # parsed UTC datetime


# ─── Cache ───────────────────────────────────────────────────────────────────

_CACHE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs", "news_cache.json"
)
_cached_events: List[NewsEvent] = []
_last_fetch_time: float = 0.0


# ─── Currency Mapping ────────────────────────────────────────────────────────

SYMBOL_CURRENCIES: Dict[str, List[str]] = {
    "EURUSD": ["EUR", "USD"],
    "EURGBP": ["EUR", "GBP"],
    "GBPUSD": ["GBP", "USD"],
}


# ─── Fetch Calendar ─────────────────────────────────────────────────────────

def fetch_weekly_calendar(
    config: Optional[NewsConfig] = None,
    force_refresh: bool = False,
) -> List[NewsEvent]:
    """
    Fetch this week's economic calendar from Forex Factory API.

    Uses local cache with configurable refresh interval.
    On API failure, returns cached data if available, otherwise empty list.

    Args:
        config: News filter configuration.
        force_refresh: Force re-fetch even if cache is fresh.

    Returns:
        List of NewsEvent for this week.
    """
    global _cached_events, _last_fetch_time

    if config is None:
        config = NewsConfig()

    if not config.enabled:
        return []

    # Check cache freshness
    cache_age_hours = (time.time() - _last_fetch_time) / 3600
    if not force_refresh and _cached_events and cache_age_hours < config.cache_refresh_hours:
        return _cached_events

    try:
        response = requests.get(config.api_url, timeout=10)
        response.raise_for_status()
        raw_events = response.json()

        events: List[NewsEvent] = []
        for item in raw_events:
            impact = item.get("impact", "")
            country = item.get("country", "")

            # Only process relevant currencies and impact levels
            if country not in config.currencies:
                continue
            if impact not in config.impact_levels:
                continue

            # Parse datetime
            event_time = None
            date_str = item.get("date", "")
            try:
                # Forex Factory format: "YYYY-MM-DDTHH:MM:SS-04:00"
                event_time = datetime.fromisoformat(date_str)
                # Convert to UTC
                event_time = event_time.astimezone(timezone.utc)
            except (ValueError, TypeError):
                pass

            events.append(NewsEvent(
                title=item.get("title", "Unknown"),
                country=country,
                date_str=date_str,
                impact=impact,
                event_time=event_time,
            ))

        _cached_events = events
        _last_fetch_time = time.time()

        # Save cache to file
        _save_cache(events)

        log_system(f"News calendar fetched: {len(events)} high-impact events this week")
        return events

    except requests.RequestException as e:
        log_system(f"News API fetch failed: {e}. Using cached data.", level=40)
        # Try loading from file cache
        if not _cached_events:
            _cached_events = _load_cache()
        return _cached_events

    except (json.JSONDecodeError, KeyError) as e:
        log_system(f"News API parse error: {e}. Using cached data.", level=40)
        if not _cached_events:
            _cached_events = _load_cache()
        return _cached_events


# ─── Cache Persistence ───────────────────────────────────────────────────────

def _save_cache(events: List[NewsEvent]):
    """Persist events to disk for crash recovery."""
    try:
        os.makedirs(os.path.dirname(_CACHE_FILE), exist_ok=True)
        data = [
            {
                "title": e.title,
                "country": e.country,
                "date_str": e.date_str,
                "impact": e.impact,
                "event_time": e.event_time.isoformat() if e.event_time else None,
            }
            for e in events
        ]
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass  # non-critical


def _load_cache() -> List[NewsEvent]:
    """Load events from disk cache."""
    try:
        if not os.path.exists(_CACHE_FILE):
            return []
        with open(_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        events = []
        for item in data:
            event_time = None
            if item.get("event_time"):
                try:
                    event_time = datetime.fromisoformat(item["event_time"])
                except (ValueError, TypeError):
                    pass
            events.append(NewsEvent(
                title=item["title"],
                country=item["country"],
                date_str=item["date_str"],
                impact=item["impact"],
                event_time=event_time,
            ))
        return events
    except (OSError, json.JSONDecodeError):
        return []


# ─── Blackout Check ─────────────────────────────────────────────────────────

def is_news_blackout(
    symbol: str,
    current_utc: datetime,
    config: Optional[NewsConfig] = None,
) -> Tuple[bool, Optional[NewsEvent]]:
    """
    Check if a news blackout is in effect for the given symbol.

    Blackout = TRUE if any High Impact event for the symbol's currencies
    is within ±blackout_minutes of current time.

    Args:
        symbol: Trading symbol (e.g. "EURUSD").
        current_utc: Current UTC datetime.
        config: News configuration.

    Returns:
        Tuple of (is_blackout, triggering_event or None).
    """
    if config is None:
        config = NewsConfig()

    if not config.enabled:
        return False, None

    # Get relevant currencies for this symbol
    currencies = SYMBOL_CURRENCIES.get(symbol, [])
    if not currencies:
        return False, None

    events = fetch_weekly_calendar(config)
    blackout_delta = timedelta(minutes=config.blackout_minutes)

    for event in events:
        if event.event_time is None:
            continue
        if event.country not in currencies:
            continue

        # Check if current time is within blackout window
        window_start = event.event_time - blackout_delta
        window_end = event.event_time + blackout_delta

        if window_start <= current_utc <= window_end:
            log_news_event(
                symbol=symbol,
                event_title=event.title,
                event_time=event.event_time.isoformat(),
                action="BLACKOUT_ACTIVE",
            )
            return True, event

    return False, None


# ─── Upcoming Events ────────────────────────────────────────────────────────

def get_upcoming_events(
    symbol: str,
    current_utc: datetime,
    hours_ahead: int = 24,
    config: Optional[NewsConfig] = None,
) -> List[NewsEvent]:
    """
    Get upcoming high-impact events for a symbol within X hours.

    Useful for logging and dashboard display.
    """
    if config is None:
        config = NewsConfig()

    currencies = SYMBOL_CURRENCIES.get(symbol, [])
    events = fetch_weekly_calendar(config)
    upcoming = []

    cutoff = current_utc + timedelta(hours=hours_ahead)

    for event in events:
        if event.event_time is None:
            continue
        if event.country not in currencies:
            continue
        if current_utc <= event.event_time <= cutoff:
            upcoming.append(event)

    return upcoming
