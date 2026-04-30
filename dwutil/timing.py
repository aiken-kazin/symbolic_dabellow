# -*- coding: utf-8 -*-

import signal
from contextlib import contextmanager

@contextmanager
def time_limit(seconds):
    """
    Limit the execution time for the code within the current scope
    to the specified duration (in sec). Raises a TimeoutError if the
    limit is exceeded.
    No limit is imposed if seconds = 0.

    Usage:
        try:
            with time_limit(...):
                # critical code block here
        except TimeoutError:
            # exception handling here
    """
    def signal_handler(signum, frame):
        raise TimeoutError(f"Execution time of code segment exceeded limit of {seconds} sec.")
    previousHandler = signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.signal(signal.SIGALRM, previousHandler)
        signal.alarm(0)
