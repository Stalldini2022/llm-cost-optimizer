"""Per-user request rate limiting with a sliding one-minute window."""
import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    """Allows at most `limit` requests per user in any rolling 60-second window.

    A sliding window is stricter than a fixed "per calendar minute" counter, which lets a user
    send 2x the limit across a minute boundary (end of one minute + start of the next).
    """

    def __init__(self, window_s=60.0, clock=time.monotonic):
        self.window_s = window_s
        self.clock = clock
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, user, limit):
        """Record a request and return (allowed, retry_after_seconds)."""
        now = self.clock()
        with self._lock:
            q = self._hits[user]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= limit:
                return False, max(0.0, self.window_s - (now - q[0]))
            q.append(now)
            return True, 0.0
