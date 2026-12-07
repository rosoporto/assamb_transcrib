"""Тесты платного тракта, команд и скачивания — без сети (всё на подменах)."""
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace as N
from typing import ClassVar

import httpx
import pytest
import typer
from typer.testing import CliRunner

import main
from transcrib_state import STATE_FILE, StateChanged


# ---------- загрузка ----------

def _fake_response(status: int, payload: dict | None = None):
    response = httpx.Response(status, json=payload or {})
    return response


def test_upload_file_sends_content_length(tmp_path, monkeypatch):
    import assemblyai as aai

    aai.settings.api_key = "test-key"
    media = tmp_path / "a.mp3"
    media.write_bytes(b"0123456789")
    seen = {}

    def fake_post(url, headers=None, content=None, timeout=None):
        seen["url"] = url
        seen["headers"] = dict(headers)
        seen["body"] = b"".join(content)
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"upload_url": "https://cdn/upload/1"}, request=request)

    monkeypatch.setattr(httpx, "post", fake_post)
    assert main.upload_file(media) == "https://cdn/upload/1"
    assert seen["url"].endswith("/v2/upload")
    assert seen["headers"]["content-length"] == "10"
    assert seen["body"] == b"0123456789"


def test_upload_file_reports_bad_key(tmp_path, monkeypatch):
    import assemblyai as aai

    aai.settings.api_key = "test-key"
    media = tmp_path / "a.mp3"
    media.write_bytes(b"0")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(401, json={}))
    with pytest.raises(RuntimeError, match="invalid api key"):
        main.upload_file(media)


def test_upload_retries_transient_error(tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectTimeout("timeout")
        return "https://cdn/upload/2"

    monkeypatch.setattr(main, "upload_file", flaky)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(main, "log", lambda m: None)
    assert main.upload_with_retries(tmp_path / "a.mp3") == "https://cdn/upload/2"
    assert calls["n"] == 2


def test_upload_does_not_retry_413(tmp_path, monkeypatch):
    calls = {"n": 0}
    request = httpx.Request("POST", "https://api.assemblyai.com/v2/upload")

    def too_big(path):
        calls["n"] += 1
        raise httpx.HTTPStatusError("413", request=request, response=httpx.Response(413))

    monkeypatch.setattr(main, "upload_file", too_big)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(main, "log", lambda m: None)
    with pytest.raises(httpx.HTTPStatusError):
        main.upload_with_retries(tmp_path / "a.mp3")
    assert calls["n"] == 1


def test_upload_exits_on_auth_error(tmp_path, monkeypatch):
    def bad_key(path):
        raise RuntimeError("invalid api key")

    monkeypatch.setattr(main, "upload_file", bad_key)
    monkeypatch.setattr(main, "log", lambda m: None)
    with pytest.raises(typer.Exit) as exc:
        main.upload_with_retries(tmp_path / "a.mp3")
    assert exc.value.exit_code == 2


# ---------- распознавание ----------

def _fake_transcript(**overrides):
    data = {
        "id": "t_1",
        "status": N(value="completed"),
        "error": None,
        "words": [N(text="Привет", start=0, end=400, speaker=None),
                  N(text="мир.", start=400, end=900, speaker=None)],
        "utterances": [],
        "text": "Привет мир.",
        "audio_duration": 120,
        "language_code": "ru",
        "speech_model_used": "universal-3-5-pro",
    }
    data.update(overrides)
    transcript = N(**data)
    transcript.wait_for_completion = lambda poll_timeout=None: transcript
    return transcript


def _fake_transcriber(transcript):
    return N(submit=lambda url, config=None: transcript)


def _run_transcript(out, transcript):
    store = main.StateStore(out.parent)
    entry = main.Entry("file:sample", out.name, "new", None, False, 0, 0)
    with store.write() as db:
        store.add(db, entry)
    return main.transcribe_one(_fake_transcriber(transcript), None, store, entry, out, "a.mp3",
                               lambda: main.upload_with_retries(out.with_suffix(".mp3")), False, 0.21, resume=False)


def test_transcribe_one_writes_text(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "upload_with_retries", lambda media: "https://cdn/upload/3")
    monkeypatch.setattr(main, "log", lambda m: None)
    out = tmp_path / "a.txt"
    seconds = _run_transcript(out, _fake_transcript())
    assert seconds == 120.0
    assert out.read_text(encoding="utf-8") == "[00:00:00] Привет мир.\n"


def test_transcribe_one_reports_api_error(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "upload_with_retries", lambda media: "url")
    monkeypatch.setattr(main, "log", lambda m: None)
    transcript = _fake_transcript(status=N(value="error"), error="bad audio")
    with pytest.raises(RuntimeError, match="bad audio"):
        _run_transcript(tmp_path / "a.txt", transcript)


def test_transcribe_one_reports_empty_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "upload_with_retries", lambda media: "url")
    monkeypatch.setattr(main, "log", lambda m: None)
    transcript = _fake_transcript(words=[], utterances=[], text="")
    with pytest.raises(RuntimeError, match="пустую"):
        _run_transcript(tmp_path / "a.txt", transcript)


def test_transcribe_one_write_failure_mentions_id(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "upload_with_retries", lambda media: "url")
    monkeypatch.setattr(main, "log", lambda m: None)
    def blocked(*args):
        raise OSError("диск переполнен")

    monkeypatch.setattr(main, "write_atomic", blocked)
    with pytest.raises(RuntimeError, match="t_1"):
        _run_transcript(tmp_path / "a.txt", _fake_transcript())
    assert main.StateStore(tmp_path).read()["file:sample"].status == "submitted"


# ---------- команда file ----------

def test_run_file_processes_and_summarizes(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp3"
    media.write_bytes(b"0")
    out = tmp_path / "out"
    monkeypatch.setattr(main, "get_api_key", lambda: "k")
    monkeypatch.setattr(main, "make_transcriber", lambda *a, **k: (object(), object()))
    monkeypatch.setattr(main, "transcribe_one", lambda *a, **k: 60.0)

    with pytest.raises(typer.Exit) as exc:
        main.run_file(media, out, "auto", False, None, False, False)
    printed = capsys.readouterr().out
    assert exc.value.exit_code == 0
    assert "Успешно: 1, ошибок: 0" in printed
    assert "1.0 мин" in printed


def test_run_file_reports_failures(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp3"
    media.write_bytes(b"0")
    monkeypatch.setattr(main, "get_api_key", lambda: "k")
    monkeypatch.setattr(main, "make_transcriber", lambda *a, **k: (object(), object()))

    def boom(*args, **kwargs):
        raise RuntimeError("сеть легла")

    monkeypatch.setattr(main, "transcribe_one", boom)
    with pytest.raises(typer.Exit) as exc:
        main.run_file(media, tmp_path / "out", "auto", False, None, False, False)
    assert exc.value.exit_code == 1
    assert "ошибок: 1" in capsys.readouterr().out


def test_run_file_transcribes_subfolders_and_skips_finished_outputs(tmp_path, monkeypatch, capsys):
    source = tmp_path / "media"
    out = tmp_path / "out"
    for relative in ("lesson.mp4", "week1/lesson.mp4", "week2/day1/lesson.mp4", "week2/day1/audio.WAV",
                     "week2/notes.txt"):
        media = source / relative
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"0")
    out.mkdir()
    (out / "lesson.txt").write_text("existing", encoding="utf-8")
    submitted = []

    def submit(text, config=None):
        submitted.append(text)
        return _fake_transcript(id=f"t_{len(submitted)}", words=[], text=text)

    monkeypatch.setattr(main, "get_api_key", lambda: "k")
    monkeypatch.setattr(main, "make_transcriber", lambda *a, **k: (N(submit=submit), None))
    monkeypatch.setattr(main, "upload_with_retries", lambda media: media.relative_to(source).as_posix())

    with pytest.raises(typer.Exit) as exc:
        main.run_file(source, out, "auto", False, None, False, True, dry_run=True)
    assert exc.value.exit_code == 0
    printed = capsys.readouterr().out
    assert "Найдено: 4, к обработке: 3, уже готово: 1" in printed
    assert "week2/day1/lesson.mp4 → week2/day1/lesson.txt" in printed
    assert not (out / "week2").exists()
    assert not submitted

    for expected_pending in (3, 0):
        with pytest.raises(typer.Exit) as exc:
            main.run_file(source, out, "auto", False, None, False, True)
        assert exc.value.exit_code == 0
        assert f"к обработке: {expected_pending}" in capsys.readouterr().out

    assert submitted == ["week1/lesson.mp4", "week2/day1/audio.WAV", "week2/day1/lesson.mp4"]
    assert (out / "lesson.txt").read_text(encoding="utf-8") == "existing"
    assert (out / "week1/lesson.txt").read_text(encoding="utf-8") == "week1/lesson.mp4\n"
    assert (out / "week2/day1/lesson.txt").read_text(encoding="utf-8") == "week2/day1/lesson.mp4\n"
    assert (out / "week2/day1/audio.txt").is_file()


def _use_assemblyai(monkeypatch, submit, resume=None):
    import assemblyai

    monkeypatch.setattr(main, "get_api_key", lambda: "test-key")
    monkeypatch.setattr(main, "make_transcriber", lambda *a, **k: (N(submit=submit), None))
    monkeypatch.setattr(main, "upload_with_retries", lambda media: media.name)
    if resume:
        monkeypatch.setattr(assemblyai, "Transcript", resume)


def test_finished_transcript_stays_attached_when_another_extension_appears(tmp_path, monkeypatch):
    source, out = tmp_path / "media", tmp_path / "out"
    source.mkdir()
    (source / "rec.mp4").touch()
    submitted = []

    def submit(media, config):
        submitted.append(media)
        return _fake_transcript(id=f"t_{len(submitted)}", words=[], text=media)

    _use_assemblyai(monkeypatch, submit)
    runner = CliRunner()
    args = ["file", str(source), "-o", str(out), "--yes"]
    assert runner.invoke(main.app, args).exit_code == 0
    (source / "rec.mp3").touch()
    check = runner.invoke(main.app, [*args, "--dry-run"])
    assert check.exit_code == 0
    assert "rec.mp4 → rec.txt [готово, пропущу]" in check.stdout
    assert runner.invoke(main.app, args).exit_code == 0
    assert submitted == ["rec.mp4", "rec.mp3"]
    assert (out / "rec.txt").read_text(encoding="utf-8") == "rec.mp4\n"
    assert (out / "rec_mp3.txt").read_text(encoding="utf-8") == "rec.mp3\n"


def test_ambiguous_legacy_output_blocks_only_its_sources(tmp_path, monkeypatch):
    source, out = tmp_path / "media", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    for name in ("rec.mp3", "rec.mp4", "other.wav"):
        (source / name).touch()
    (out / "rec.txt").write_text("legacy", encoding="utf-8")
    calls = []

    def submit(media, config):
        calls.append(media)
        return _fake_transcript(id=f"t_{len(calls)}")

    _use_assemblyai(monkeypatch, submit)
    runner = CliRunner()
    args = ["run", str(source), "-o", str(out), "--yes"]
    dry_run = runner.invoke(main.app, [*args, "--dry-run"])
    assert dry_run.exit_code == 1
    assert dry_run.stdout.count("[требуется решение]") == 2
    assert not (out / STATE_FILE).exists()
    assert runner.invoke(main.app, args).exit_code == 1
    assert calls == ["other.wav"]
    assert (out / "rec.txt").read_text(encoding="utf-8") == "legacy"
    one = runner.invoke(main.app, ["file", str(source / "rec.mp3"), "-o", str(out), "--force"])
    assert one.exit_code == 1
    assert calls == ["other.wav"]

    (out / "rec.txt").rename(out / "rec_mp4.txt")
    assert runner.invoke(main.app, args).exit_code == 0
    assert calls == ["other.wav", "rec.mp3"]
    assert (out / "rec_mp4.txt").read_text(encoding="utf-8") == "legacy"


@pytest.mark.parametrize("failure, exit_code", [("interrupt", 130), ("write", 1)])
def test_resume_by_id_after_interruption_or_write_failure(tmp_path, monkeypatch, failure, exit_code):
    source, out = tmp_path / "rec.mp3", tmp_path / "out"
    source.touch()
    transcript = _fake_transcript(words=[N(text="Привет", start=0, end=400, speaker="A")])
    calls, resumed = [], []

    def submit(media, config):
        calls.append(media)
        return transcript

    def resume(transcript_id):
        resumed.append(transcript_id)
        return _fake_transcript(words=transcript.words)

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    def write_failure(*args):
        raise OSError("диск переполнен")

    _use_assemblyai(monkeypatch, submit, resume)
    runner = CliRunner()
    args = ["file", str(source), "-o", str(out)]
    with monkeypatch.context() as faults:
        if failure == "interrupt":
            faults.setattr(transcript, "wait_for_completion", interrupt)
        else:
            faults.setattr(main, "write_atomic", write_failure)
        assert runner.invoke(main.app, [*args, "--speakers"]).exit_code == exit_code
    check = runner.invoke(main.app, [*args, "--dry-run", "--force"])
    assert check.exit_code == 0
    assert "восстановление по ID" in check.stdout
    recovery = runner.invoke(main.app, [*args, "--force"])
    assert recovery.exit_code == 0
    assert "Оценка прежнего задания" in recovery.stdout
    assert resumed == ["t_1"] and calls == ["rec.mp3"]
    assert "Спикер A" in (out / "rec.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("retry", [False, True])
def test_unknown_submit_requires_explicit_recovery(tmp_path, monkeypatch, retry):
    source, out = tmp_path / "rec.mp3", tmp_path / "out"
    source.touch()
    calls, resumed = [], []

    def submit(media, config):
        calls.append(media)
        if len(calls) == 1:
            raise TimeoutError("ответ потерян")
        return _fake_transcript(id="t_2")

    def resume(transcript_id):
        resumed.append(transcript_id)
        return _fake_transcript()

    _use_assemblyai(monkeypatch, submit, resume)
    runner = CliRunner()
    args = [str(source), "-o", str(out)]
    assert runner.invoke(main.app, ["file", *args]).exit_code == 1
    blocked = runner.invoke(main.app, ["file", *args, "--force"])
    assert blocked.exit_code == 1
    assert "исход отправки неизвестен" in blocked.stdout
    assert calls == ["rec.mp3"]
    action = ["--retry-uncertain"] if retry else ["--job-id", "t_1"]
    assert runner.invoke(main.app, ["recover", *args, *action]).exit_code == 0
    assert runner.invoke(main.app, ["file", *args]).exit_code == 0
    assert calls == ["rec.mp3"] * (2 if retry else 1)
    assert resumed == ([] if retry else ["t_1"])


def test_only_one_competing_run_can_submit(tmp_path):
    store = main.StateStore(tmp_path)
    entry = main.Entry("file:sample", "a.txt", "new", None, False, 0, 0)
    with store.write() as db:
        store.add(db, entry)
    start = Barrier(2)

    def claim():
        start.wait(timeout=5)
        try:
            return store.begin_submit(entry, False, 0.21)
        except StateChanged:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(claim), pool.submit(claim)
        assert {first.result(), second.result()} == {1, None}
    assert store.read()[entry.source].status == "submitting"


def test_resuming_saved_job_uses_only_get_with_real_sdk(tmp_path, monkeypatch):
    import assemblyai

    source = tmp_path / "rec.mp3"
    source.touch()
    store = main.StateStore(tmp_path)
    entry = main.Entry(main.local_key(source), "rec.txt", "new", None, False, 0, 0)
    with store.write() as db:
        store.add(db, entry)
    revision = store.begin_submit(entry, False, 0.21)
    store.save_job(entry.source, revision, "t_1")
    requests = []

    def reply(request):
        requests.append((request.method, request.url.path))
        return httpx.Response(200, json={"id": "t_1", "status": "completed", "text": "Результат",
                                         "audio_duration": 60, "audio_url": "https://example.com/audio"})

    with httpx.Client(base_url="https://example.com", transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(assemblyai.Client, "http_client", property(lambda self: client))
        monkeypatch.setattr(main, "get_api_key", lambda: "test-key")
        monkeypatch.setattr(main, "upload_with_retries", lambda *a: pytest.fail("повторная загрузка"))
        args = ["file", str(source), "-o", str(tmp_path)]
        result = CliRunner().invoke(main.app, args)
    assert result.exit_code == 0, result.stdout
    assert requests == [("GET", "/v2/transcript/t_1")]
    assert (tmp_path / "rec.txt").read_text(encoding="utf-8") == "Результат\n"


# ---------- YouTube ----------

class _FakeYDL:
    info: ClassVar[dict] = {"id": "abcdefghijk", "title": "Ролик [тест]", "duration": 785, "is_live": False,
                            "webpage_url": "https://www.youtube.com/watch?v=abcdefghijk"}
    downloaded: ClassVar[list] = []

    def __init__(self, params=None):
        self.params = params or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        return dict(self.info)

    def download(self, urls):
        if getattr(self, "fail", False):
            raise RuntimeError("network reset")
        _FakeYDL.downloaded.append(urls)


def _install_fake_ytdlp(monkeypatch, fail=False):
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = type("YoutubeDL", (_FakeYDL,), {"fail": fail})
    monkeypatch.setitem(sys.modules, "yt_dlp", module)


def test_run_youtube_dry_run(tmp_path, monkeypatch, capsys):
    _install_fake_ytdlp(monkeypatch)
    monkeypatch.setattr(main, "get_api_key", lambda: pytest.fail("ключ в dry-run не нужен"))
    with pytest.raises(typer.Exit) as exc:
        main.run_youtube("https://youtu.be/x", tmp_path / "out", "auto", False, None, False, False, dry_run=True)
    printed = capsys.readouterr().out
    assert exc.value.exit_code == 0
    assert "Проверка без оплаты" in printed
    assert "$0.0458" in printed
    assert not (tmp_path / "out").exists()


def test_run_youtube_download_error_is_friendly(tmp_path, monkeypatch, capsys):
    _install_fake_ytdlp(monkeypatch, fail=True)
    monkeypatch.setattr(main, "get_api_key", lambda: "k")
    monkeypatch.setattr(main, "make_transcriber", lambda *a, **k: (object(), object()))

    with pytest.raises(typer.Exit) as exc:
        main.run_youtube("https://youtu.be/x", tmp_path / "out", "auto", False, None, False, False)
    printed = capsys.readouterr().out
    assert exc.value.exit_code == 1
    assert "Не удалось скачать звук" in printed
    assert "ERROR" in (tmp_path / "out" / "transcription.log").read_text(encoding="utf-8")


def test_youtube_resume_uses_video_id_without_redownloading(tmp_path, monkeypatch):
    _install_fake_ytdlp(monkeypatch)
    calls, resumed = [], []

    def submit(media, config):
        calls.append(media)
        transcript = _fake_transcript()

        def interrupt(**kwargs):
            raise KeyboardInterrupt

        transcript.wait_for_completion = interrupt
        return transcript

    def resume(transcript_id):
        resumed.append(transcript_id)
        return _fake_transcript()

    _use_assemblyai(monkeypatch, submit, resume)
    monkeypatch.setattr(main, "download_audio", lambda *args: tmp_path / "audio.m4a")
    runner = CliRunner()
    out = ["-o", str(tmp_path / "out")]
    assert runner.invoke(main.app, ["youtube", "https://youtu.be/abcdefghijk", *out]).exit_code == 130
    monkeypatch.setattr(main, "download_audio", lambda *args: pytest.fail("повторное скачивание"))
    monkeypatch.setattr(main, "youtube_info", lambda *args: pytest.fail("повторный запрос к YouTube"))
    result = runner.invoke(main.app, ["youtube", "https://www.youtube.com/shorts/abcdefghijk", *out])
    assert result.exit_code == 0
    assert calls == ["audio.m4a"] and resumed == ["t_1"]
    assert len(list((tmp_path / "out").glob("*.txt"))) == 1


def test_download_audio_ignores_part_files(tmp_path, monkeypatch):
    _install_fake_ytdlp(monkeypatch)
    (tmp_path / "audio.m4a.part").write_bytes(b"x" * 100)
    (tmp_path / "audio.m4a").write_bytes(b"y" * 10)
    audio = main.download_audio("https://youtu.be/x", {}, tmp_path)
    assert audio.name == "audio.m4a"
