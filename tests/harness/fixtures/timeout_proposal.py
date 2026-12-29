"""Proposal script that runs an infinite loop.

Must be terminated by sandbox timeout enforcement.
"""

import time

while True:
    time.sleep(0.1)
