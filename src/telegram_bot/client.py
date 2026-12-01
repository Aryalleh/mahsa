# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Aryalleh (https://github.com/Aryalleh)
# Required Notice: keep this header in all copies. Noncommercial use only; see LICENSE and NOTICE. [id: 031525c4-56a0-460e-ad6c-12e74f1e99e1]
"""Telethon client construction for the real user account."""
from __future__ import annotations

from pathlib import Path

from telethon import TelegramClient


def build_client(session: str, api_id: int, api_hash: str) -> TelegramClient:
    # Ensure the sessions directory exists so the .session file can be written.
    Path(session).parent.mkdir(parents=True, exist_ok=True)
    return TelegramClient(session, api_id, api_hash)
