"""Classic Social Theory RAG Engine."""

import asyncio
import sys

__version__ = "0.5.0"


def ensure_windows_selector_event_loop() -> None:
    """Switch Windows asyncio policy to SelectorEventLoop required by psycopg3 async."""
    if sys.platform == "win32":
        policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy_cls is not None and not isinstance(
            asyncio.get_event_loop_policy(), policy_cls
        ):
            asyncio.set_event_loop_policy(policy_cls())


ensure_windows_selector_event_loop()
