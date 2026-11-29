from types import SimpleNamespace

import kino


def _make_mock_client(parsed):
    def parse(**kwargs):
        if kwargs.get("response_format") is kino.Filters:
            res = kino.Filters()
        else:
            res = parsed
        msg = SimpleNamespace(parsed=res, refusal=None, content=None)
        choice = SimpleNamespace(message=msg, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=50, completion_tokens=15)
        return SimpleNamespace(choices=[choice], usage=usage)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))


def test_clarify_returns_empty_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(kino, "CALLS_LOG", tmp_path / "calls.jsonl")
    parsed = kino.RecommendationResponse(
        status="clarify",
        reason="Какой жанр или настроение вам ближе — комедия, драма или триллер?",
        picks=[],
    )
    client = _make_mock_client(parsed)
    films = [{"id": "tt0374089", "title": "Кочевник", "year": 2005, "minutes": 112, "genres": ["История"], "languages": ["kk"], "description": "Фильм."}]
    outcome, ids = kino.pick(client, "gpt-4o-mini", "посоветуй что-нибудь", films)
    assert outcome == "clarify"
    assert ids == []


def test_bot_session_more_and_exclusions():
    import bot

    films = [
        {"id": "f1", "title": "Кочевник", "year": 2005, "minutes": 112, "genres": ["История"], "languages": ["kk"], "description": "1"},
        {"id": "f2", "title": "Томирис", "year": 2019, "minutes": 155, "genres": ["История"], "languages": ["kk"], "description": "2"},
        {"id": "f3", "title": "Брат", "year": 1997, "minutes": 100, "genres": ["Драма"], "languages": ["ru"], "description": "3"},
    ]
    session = bot.DialogSession()
    session.shown_ids.add("f1")
    session.add_exclusion("уже смотрел Брат")

    available = session.filter_films(films)
    available_ids = [f["id"] for f in available]
    assert "f1" not in available_ids
    assert "f3" not in available_ids
    assert available_ids == ["f2"]
