"""Regression anchor: ingesting inbound channel files must not block the event loop.

``ChannelManager``'s ``_ingest_inbound_files`` ensures the thread uploads
directory (``mkdir``), enumerates it (``iterdir`` / ``is_file``) to de-duplicate
filenames, and writes each downloaded attachment to disk
(``write_upload_file_no_symlink``) — all blocking filesystem IO. The async
function offloads the directory prep and every per-file write via
``asyncio.to_thread`` while keeping the genuinely async network read
(``file_reader``) on the loop. If any of that regresses back onto the event
loop, the strict Blockbuster gate raises ``BlockingError`` and this test fails.

Slack/Discord attachment downloads also keep native TLS trust loading off-loop.
Their tests retain real HTTPX clients and assert thread identity explicitly,
including initialization cancellation and cleanup.

Imports are kept at module top so any import-time IO runs at collection (outside
the gate); the surface under test runs on the event loop inside the gated test.
"""

from __future__ import annotations

import asyncio
import ssl
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from slack_sdk import WebClient

from app.channels import manager as mgr
from app.channels.discord import DiscordChannel
from app.channels.message_bus import INBOUND_FILE_CONTENT_KEY, InboundMessage, MessageBus
from app.channels.slack import SlackChannel
from deerflow.uploads.manager import get_uploads_dir

pytestmark = pytest.mark.asyncio


async def test_ingest_inbound_files_does_not_block_event_loop(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))
    # Rebuild the cached Paths against the tmp home so uploads resolve under it.
    import deerflow.config.paths as paths_mod

    monkeypatch.setattr(paths_mod, "_paths", None)

    # Swap the network reader for an in-memory one: no real HTTP, so the only IO
    # left for this anchor to guard is the filesystem work.
    async def _fake_reader(f, client):
        return b"payload-bytes"

    monkeypatch.setattr(mgr, "_read_http_inbound_file", _fake_reader)

    msg = InboundMessage(
        channel_name="unit-test-channel",  # absent from INBOUND_FILE_READERS -> default reader
        chat_id="c1",
        user_id="u1",
        text="hi",
        files=[{"type": "file", "filename": "report.txt"}],
    )

    created = await mgr._ingest_inbound_files("t1", msg)

    assert len(created) == 1
    assert created[0]["filename"] == "report.txt"
    written = await asyncio.to_thread(lambda: (get_uploads_dir("t1") / "report.txt").exists())
    assert written, "inbound file should be written under the tmp uploads dir"


@pytest.fixture(params=["slack", "discord"])
def inbound_attachment(request, monkeypatch, tmp_path):
    # Keep the real HTTPX constructor, independent of the test host's proxies.
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    token = "synthetic-bot-token"
    if request.param == "slack":
        channel = SlackChannel(MessageBus(), {"bot_token": token})
        channel._web_client = WebClient(token=token)
        url_key = "url_private_download"
        url = "https://files.slack.com/files-pri/T-F/download/report.pdf"
        authorization = f"Bearer {token}"
    else:
        channel = DiscordChannel(MessageBus(), {"bot_token": token, "channel_store": SimpleNamespace(channels_dir=tmp_path)})
        url_key = "url"
        url = "https://cdn.discordapp.com/attachments/1/2/report.pdf"
        authorization = f"Bot {token}"
    msg = InboundMessage(
        channel.name,
        "chat-1",
        "user-1",
        "caption",
        files=[{"type": "file", "filename": "report.pdf", "mime_type": "application/pdf", "size": 4, url_key: url}],
    )
    return channel, msg, url, authorization


@pytest.mark.parametrize("outcome", ["success", "http-error", "over-limit", "init-error"])
async def test_attachment_tls_runs_off_loop_and_download_closes(inbound_attachment, outcome, monkeypatch, caplog):
    channel, msg, url, authorization = inbound_attachment
    loop_thread = threading.get_ident()
    load_certificates = ssl.SSLContext.load_verify_locations
    exit_client = httpx.AsyncClient.__aexit__
    certificate_threads = []
    requests = []
    closed_clients = []
    sensitive_detail = "synthetic-private-certificate-path"

    class Body(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"da"
            yield b"ta"

        async def aclose(self):
            self.closed = True

    body = Body()

    def record_certificates(self, *args, **kwargs):
        certificate_threads.append(threading.get_ident())
        if outcome == "init-error":
            raise OSError(sensitive_detail)
        assert self.verify_mode == ssl.CERT_REQUIRED
        assert self.check_hostname
        return load_certificates(self, *args, **kwargs)

    async def respond(self, request):
        assert threading.get_ident() == loop_thread
        requests.append(request)
        return httpx.Response(503 if outcome == "http-error" else 200, request=request, stream=body)

    async def record_exit(self, *exc_info):
        await exit_client(self, *exc_info)
        closed_clients.append(self.is_closed)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", record_certificates)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    monkeypatch.setattr(httpx.AsyncClient, "__aexit__", record_exit)
    if outcome == "over-limit":
        module = "slack" if channel.name == "slack" else "discord"
        monkeypatch.setattr(f"app.channels.{module}.{module.upper()}_MAX_INBOUND_FILE_BYTES", 3)
        msg.files[0].pop("size")  # Exercise the streamed cap, not the metadata gate.

    result = await channel.receive_file(msg, "thread-1")

    # Blockbuster does not intercept every native SSL call, and receive_file
    # catches Exception. Check the actual primitive's thread explicitly.
    assert certificate_threads
    assert loop_thread not in certificate_threads
    assert sensitive_detail not in caplog.text
    if outcome == "init-error":
        assert requests == []
        assert closed_clients == []
    else:
        assert len(requests) == 1
        assert requests[0].method == "GET"
        assert str(requests[0].url) == url
        assert requests[0].headers["Authorization"] == authorization
        assert requests[0].headers["Accept-Encoding"] == "identity"
        assert set(requests[0].extensions["timeout"].values()) == {20.0}
        assert body.closed
        assert closed_clients == [True]
    if outcome == "success":
        assert result.text == "caption"
        assert result.files == [{"type": "file", "filename": "report.pdf", "mime_type": "application/pdf", "size": 4, INBOUND_FILE_CONTENT_KEY: b"data"}]
    else:
        assert result.files == []
        assert ("download limit" if outcome == "over-limit" else "download failed") in result.text


@pytest.mark.parametrize("failure", [None, "construction", "close"], ids=["client-built", "construction-failed", "close-failed"])
async def test_attachment_cancelled_initialization_drains_and_closes(inbound_attachment, failure, monkeypatch, caplog):
    channel, msg, _, _ = inbound_attachment
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    original_init = httpx.AsyncClient.__init__
    original_close = httpx.AsyncClient.aclose
    clients = []
    closed = []
    requests = []
    sensitive_detail = "synthetic-sensitive-construction-detail"

    def gated_init(self, *args, **kwargs):
        assert threading.get_ident() != loop_thread, "attachment client construction must run off the event loop"
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(10), "the constructor was never released"
            if failure == "construction":
                raise RuntimeError(sensitive_detail)
            original_init(self, *args, **kwargs)
            clients.append(self)
        finally:
            loop.call_soon_threadsafe(finished.set)

    async def record_close(self):
        assert threading.get_ident() == loop_thread
        await original_close(self)
        closed.append(self.is_closed)
        if failure == "close":
            raise RuntimeError(sensitive_detail)

    async def refuse(self, request):
        requests.append(request)
        raise AssertionError("cancelled initialization must not send a request")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", gated_init)
    monkeypatch.setattr(httpx.AsyncClient, "aclose", record_close)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)
    pending = asyncio.create_task(channel.receive_file(msg, "thread-1"))
    start_waiter = asyncio.create_task(started.wait())
    try:
        done, _ = await asyncio.wait({pending, start_waiter}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        if pending in done:
            await pending
        assert start_waiter in done, "the off-loop constructor never started"
        for _ in range(2):
            pending.cancel()
            checkpoint = loop.create_future()
            loop.call_soon(checkpoint.set_result, None)
            await checkpoint
            assert not pending.done(), "cancellation escaped before constructor cleanup"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=10)

        assert requests == []
        assert closed == ([] if failure == "construction" else [True])
        if failure:
            assert "cleanup after cancellation failed (RuntimeError)" in caplog.text
        assert sensitive_detail not in caplog.text
    finally:
        release.set()
        pending.cancel()
        start_waiter.cancel()
        await asyncio.gather(pending, start_waiter, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), timeout=10)
        for client in clients:
            if not client.is_closed:
                await original_close(client)
