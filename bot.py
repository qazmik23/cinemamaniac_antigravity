import html
import io
import json
import os
import re
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

import kino

EXCLUSION_RE = re.compile(
    r"(?:уже\s+смотрел[а]?|видел[а]?|не\s+предлагай|кроме)\s+(.+)",
    re.IGNORECASE,
)


@dataclass
class DialogSession:
    shown_ids: set[str] = field(default_factory=set)
    excluded_titles: list[str] = field(default_factory=list)
    last_query: str = ""
    pending_clarify: str = ""

    def add_exclusion(self, text: str) -> str | None:
        m = EXCLUSION_RE.search(text.strip())
        if not m:
            return None
        title = m.group(1).strip(" .!?«»\"'")
        if title and title.lower() not in self.excluded_titles:
            self.excluded_titles.append(title.lower())
        return title

    def filter_films(self, films: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for f in films:
            fid = str(f.get("id", ""))
            title_low = str(f.get("title", "")).lower()
            if fid in self.shown_ids:
                continue
            if any(excl in title_low for excl in self.excluded_titles):
                continue
            result.append(f)
        return result


SESSIONS: dict[int, DialogSession] = {}
FILMS_DATA: list[dict[str, Any]] = []
API_CLIENT: OpenAI | None = None
MODEL_NAME: str = "gpt-4o-mini"


def _get_session(chat_id: int) -> DialogSession:
    if chat_id not in SESSIONS:
        SESSIONS[chat_id] = DialogSession()
    return SESSIONS[chat_id]


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat is None or update.message is None:
        return
    SESSIONS[update.effective_chat.id] = DialogSession()
    await update.message.reply_text(
        "Привет! Я Киноманьяк. Напиши, какой фильм хочешь посмотреть.\n"
        "Можно писать «Ещё» для новых вариантов или «уже смотрел ...» для исключения.\n"
        "Команда /reset сбрасывает историю диалога."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat is None or update.message is None or not update.message.text:
        return

    chat_id = update.effective_chat.id
    text = update.message.text.strip()
    session = _get_session(chat_id)

    excl = session.add_exclusion(text)
    if excl and not session.last_query:
        await update.message.reply_text(f"Запомнил: исключаю «{excl}» до конца разговора. Какой фильм подобрать?")
        return

    if text.lower() in {"ещё", "еще", "другие", "дальше"}:
        if not session.last_query:
            await update.message.reply_text("Сначала напиши запрос, например: «лёгкая комедия на вечер».")
            return
        query = session.last_query
    elif excl and session.last_query:
        query = session.last_query
    elif session.pending_clarify:
        query = f"{session.pending_clarify} ({text})" if len(text.split()) == 1 else text
        session.pending_clarify = ""
        session.last_query = query
    else:
        query = text
        session.last_query = text

    available = session.filter_films(FILMS_DATA)
    if not available:
        await update.message.reply_text("В каталоге больше не осталось новых фильмов по вашим условиям. Нажмите /reset.")
        return

    buf = io.StringIO()
    with redirect_stdout(buf):
        outcome, ids = kino.pick_big(API_CLIENT, MODEL_NAME, query, available)
    output_text = buf.getvalue().strip()

    if outcome == "ok":
        session.shown_ids.update(ids)
        lines = output_text.splitlines()
        formatted = []
        for line in lines:
            if line.startswith("- "):
                formatted.append(f"🎬 <b>{html.escape(line[2:])}</b>")
            else:
                formatted.append(html.escape(line))
        await update.message.reply_text("\n".join(formatted) or "Подобрал фильмы!", parse_mode="HTML")
    elif outcome == "clarify":
        session.pending_clarify = query
        session.last_query = ""
        await update.message.reply_text(output_text or "Уточните, пожалуйста, какой жанр или настроение вам ближе?")
    else:
        await update.message.reply_text(output_text or "Подходящих фильмов не найдено.")


def main() -> None:
    global FILMS_DATA, API_CLIENT, MODEL_NAME
    load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("В .env не найден TELEGRAM_BOT_TOKEN")

    films_file = "films_big.json" if Path("films_big.json").exists() else "films.json"
    FILMS_DATA = json.loads(Path(films_file).read_text(encoding="utf-8"))
    MODEL_NAME = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    API_CLIENT = OpenAI()

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print(f"Бот запущен (модель: {MODEL_NAME})...")
    app.run_polling()


if __name__ == "__main__":
    main()
