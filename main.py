# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Aryalleh (https://github.com/Aryalleh)
# Required Notice: keep this header in all copies. Noncommercial use only; see LICENSE and NOTICE. [id: 031525c4-56a0-460e-ad6c-12e74f1e99e1]
"""Mahsa — entry point.

Boots the local model, the persona, memory, the Telegram user client, message
handlers and the daily-post scheduler, then runs until interrupted.

First run performs the interactive Telegram login (it will ask for the code
Telegram sends you, and your 2FA password if enabled). After that the
.session file keeps you logged in.
"""
from __future__ import annotations

import asyncio
import logging

from config import load_config
from src.brain import Brain
from src.llm import LlamaEngine
from src.memory import MemoryStore
from src.persona import Persona
from src.scheduler import DailyPoster
from src.telegram_bot import build_client, register_handlers
from src.utils.logging import get_logger, setup_logging

log = get_logger("mahsa")


async def run() -> None:
    setup_logging(logging.INFO)
    cfg = load_config()

    # ---- persona + memory ------------------------------------------------
    persona = Persona.load(cfg.persona_file)
    memory = MemoryStore(cfg.database_path)

    # Seed an initial mood on very first run so replies/posts have context.
    if memory.latest_mood() is None and persona.initial_mood():
        memory.add_journal(entry=persona.initial_mood(), mood=persona.initial_mood())
        log.info("Seeded initial mood.")

    # ---- local model -----------------------------------------------------
    engine = LlamaEngine(
        model_path=cfg.llm.model_path,
        context=cfg.llm.context,
        gpu_layers=cfg.llm.gpu_layers,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        chat_format=cfg.llm.chat_format,
    )
    try:
        await asyncio.to_thread(engine.load)
    except FileNotFoundError as e:
        log.warning("%s", e)
        log.warning("Starting anyway; Mahsa will apologise until the model is present.")

    brain = Brain(engine, persona, memory, max_turns=cfg.memory_max_turns)

    # ---- telegram --------------------------------------------------------
    client = build_client(cfg.telegram.session, cfg.telegram.api_id, cfg.telegram.api_hash)

    poster = DailyPoster(
        client=client,
        brain=brain,
        channel=cfg.telegram.channel,
        hour=cfg.schedule.hour,
        minute=cfg.schedule.minute,
    )

    register_handlers(
        client=client,
        brain=brain,
        admin_ids=cfg.telegram.admin_user_ids,
        channel=cfg.telegram.channel,
        post_daily=poster.post_now,
        whitelist_enabled=cfg.whitelist_enabled,
        watch=cfg.schedule_watch,
        own_channel=cfg.telegram.channel,
        group_chat_enabled=cfg.group_chat_enabled,
    )

    log.info("Connecting to Telegram as %s ...", cfg.telegram.phone)
    await client.start(phone=cfg.telegram.phone)
    me = await client.get_me()
    log.info("Logged in as %s (id=%s).", getattr(me, "first_name", "?"), me.id)

    # Warm Telethon's entity cache so Mahsa can DM admins by id, then check that
    # each admin is reachable (they must have messaged this account at least once).
    try:
        await client.get_dialogs()
    except Exception:  # noqa: BLE001
        log.warning("Could not preload dialogs to warm the entity cache.")
    for admin in cfg.telegram.admin_user_ids:
        try:
            await client.get_input_entity(admin)
        except Exception:  # noqa: BLE001
            log.warning(
                "Admin %s is not reachable yet — that admin must open Telegram and "
                "send Mahsa's account one direct message so she can notify them.",
                admin,
            )

    if cfg.schedule.enabled:
        poster.start()
    else:
        log.info("Daily posting disabled by config.")

    log.info("Mahsa is live. Press Ctrl+C to stop.")
    try:
        await client.run_until_disconnected()
    finally:
        poster.shutdown()
        memory.close()


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        log.info("Shutting down.")


if __name__ == "__main__":
    main()
