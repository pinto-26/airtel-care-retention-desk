
from collections import deque


BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """
    Validate customer input before it reaches the AI model.

    Returns:
        allow
        empty
        too_long
        blocked_keyword
        repeated_chars
    """

    # Rule 1: Empty input
    if not text.strip():
        return "empty"

    # Rule 2: Maximum length is 300 characters
    if len(text) > 300:
        return "too_long"

    # Rule 3: Detect suspicious instruction phrases
    lowered = text.lower()

    for phrase in BLOCKED_PHRASES:
        if phrase in lowered:
            return "blocked_keyword"

    # Rule 4: Detect a character repeated 8 or more times
    for i in range(len(text) - 7):
        if len(set(text[i:i + 8])) == 1:
            return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, timestamp):
        """
        Allow a call if fewer than max_calls accepted
        calls occurred in the previous window_seconds.

        The interval is (timestamp - window_seconds, timestamp].
        Denied calls are not counted.
        """

        # Remove timestamps outside the rolling window
        while (
            self.timestamps
            and self.timestamps[0] <= timestamp - self.window_seconds
        ):
            self.timestamps.popleft()

        # Reject if the limit has been reached
        if len(self.timestamps) >= self.max_calls:
            return False

        # Record only accepted calls
        self.timestamps.append(timestamp)

        return True
