"""
timeutils.py
-------------
Timestamps are stored in the database as naive UTC (datetime.utcnow()).
Showing them as-is made every time look hours off, because the server clock
(and Render) runs in UTC. The `localtime` template filter converts a stored
UTC value to Config.DISPLAY_TIMEZONE for display:

    {{ document.uploaded_at|localtime }}                -> 2026-10-06 10:36
    {{ user.created_at|localtime('%Y-%m-%d') }}         -> 2026-10-06
"""

from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None


def _get_timezone(name):
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass  # tz database missing (common on Windows without the `tzdata` package)
    if name == "Asia/Kathmandu":
        return timezone(timedelta(hours=5, minutes=45))   # Nepal has no daylight saving
    return timezone.utc


def register_time_filter(app):
    tz = _get_timezone(app.config.get("DISPLAY_TIMEZONE", "UTC"))

    @app.template_filter("localtime")
    def localtime(value, fmt="%Y-%m-%d %H:%M"):
        if not value:
            return "-"
        if value.tzinfo is None:                       # stored values are naive UTC
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(tz).strftime(fmt)
