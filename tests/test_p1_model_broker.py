"""Exercise the host/socket/container-client boundary with a fake HTTP provider."""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial

import httpx
import pytest

from harness import auth, decision_client, preflight
from harness.auth import AuthRefreshError, CodexCredentials
from harness.decision_client import OpenAICodexClient
from scripts import p1_model_broker
from scripts.p1_model_broker import BrokerServer


@contextmanager
def running_broker(
    tmp_path,
    monkeypatch,
    *,
    concurrency=2,
    fail=False,
    auth_fail=False,
    provider_error=None,
    provider_status=None,
    recover=False,
    expired=False,
    credential_file=None,
    answer="model answer",
    **limits,
):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    provider_requests = []
    auth_threads = []
    active = 0
    peak = 0
    lock = threading.Lock()

    def load_credentials(path):
        auth_threads.append(threading.current_thread().name)
        assert threading.current_thread() is not threading.main_thread(), (
            "isolated client attempted to read host credentials"
        )
        return CodexCredentials(
            "host-token", "host-refresh", 0 if expired else 9999999999, "host-account"
        )

    monkeypatch.setattr(decision_client, "load_codex_credentials", load_credentials)
    if credential_file is None:
        monkeypatch.setattr(p1_model_broker, "load_codex_credentials", load_credentials)
    monkeypatch.setattr(
        decision_client, "ensure_fresh_token", lambda creds, **kw: creds
    )
    monkeypatch.setattr(
        preflight,
        "load_codex_credentials",
        lambda path: pytest.fail("container preflight read credentials"),
    )

    def respond(request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            provider_requests.append((str(request.url), json.loads(request.content)))
        try:
            time.sleep(0.025)
            if fail:
                raise RuntimeError("SECRET_HOST_TOKEN /host/private/path")
            if provider_error is not None:
                raise provider_error("SECRET_HOST_TOKEN /host/private/path")
            if provider_status is not None and (
                not recover or len(provider_requests) == 1
            ):
                return httpx.Response(provider_status)
            events = [
                {"type": "response.output_text.delta", "delta": answer},
                {
                    "type": "response.completed",
                    "response": {"status": "completed", "usage": {"total_tokens": 42}},
                },
            ]
            return httpx.Response(
                200, text="\n".join("data: " + json.dumps(event) for event in events)
            )
        finally:
            with lock:
                active -= 1

    providers = queue.Queue()
    for _ in range(12):
        providers.put(
            OpenAICodexClient(
                model="gpt-6.2-sol",
                reasoning_effort="high",
                auth_file=credential_file,
                _credential_loader=p1_model_broker._load_host_credentials,
                _http_client=httpx.Client(transport=httpx.MockTransport(respond)),
            )
        )
    socket_path = tmp_path / "broker" / "model.sock"
    transcripts = tmp_path / "host-transcripts"
    auth_checks = []

    def auth_check():
        auth_checks.append(True)
        if auth_fail:
            raise ValueError("SECRET_HOST_TOKEN /host/auth.json")
        if credential_file is not None:
            p1_model_broker._load_host_credentials(credential_file)

    server = BrokerServer(
        socket_path,
        transcripts,
        max_concurrent=concurrency,
        provider_factory=providers.get,
        auth_check=auth_check,
        **limits,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            socket_path,
            transcripts,
            provider_requests,
            auth_checks,
            auth_threads,
            lambda: peak,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        while not providers.empty():
            providers.get_nowait().close()


def test_socket_client_guides_leaves_and_preflight_keep_credentials_on_host(
    tmp_path, monkeypatch
):
    with running_broker(tmp_path, monkeypatch) as state:
        socket_path, transcripts, requests, auth_checks, auth_threads, _ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        run_dir = tmp_path / "isolated-run"
        client = OpenAICodexClient(llm_log_mode="files", run_dir=run_dir)
        try:
            assert client.model == "gpt-6.2-sol"
            assert client.reasoning_effort == "high"
            assert preflight._auth_issues(client) == ()
            assert auth_checks == [True]
            for label in ("guide", "leaf_0"):
                assert (
                    client.invoke(
                        [{"role": "user", "content": "fresh case observation"}],
                        instructions="case instructions",
                        log_label=label,
                    )
                    == "model answer"
                )
                assert client.last_total_tokens == 42
        finally:
            client.close()
        assert auth_threads and all(
            "process_request_thread" in name for name in auth_threads
        )
        assert len(requests) == 2
        for url, payload in requests:
            assert url == "https://chatgpt.com/backend-api/codex/responses"
            assert payload == {
                "model": "gpt-6.2-sol",
                "reasoning": {"effort": "high"},
                "instructions": "case instructions",
                "input": [{"role": "user", "content": "fresh case observation"}],
                "stream": True,
                "store": False,
            }
        records = [json.loads(path.read_text()) for path in transcripts.glob("*.json")]
        assert {record["request"]["log_label"] for record in records} == {
            "guide",
            "leaf_0",
        }
        assert all(record["usage"] == {"total_tokens": 42} for record in records)
        assert all(record["cost_usd"] is None for record in records)
        assert all(record["status"] == "completed" for record in records)
        artifacts = list((run_dir / "llm").glob("*request.json"))
        assert len(artifacts) == 2
        for artifact in artifacts:
            request = json.loads(artifact.read_text())
            assert request["model"] == "gpt-6.2-sol"
            assert request["reasoning_effort"] == "high"
        assert len(list((run_dir / "llm").glob("*response.txt"))) == 2
        assert "host-token" not in json.dumps(records)
        assert socket_path.stat().st_mode & 0o777 == 0o600
        assert all(
            path.stat().st_mode & 0o777 == 0o600 for path in transcripts.glob("*.json")
        )
    assert not socket_path.exists()


def test_broker_bounds_concurrency_without_mixing_transcripts(tmp_path, monkeypatch):
    with running_broker(tmp_path, monkeypatch, concurrency=2) as state:
        socket_path, transcripts, requests, _, _, peak = state

        def invoke(index):
            with httpx.Client(
                transport=httpx.HTTPTransport(uds=str(socket_path))
            ) as client:
                response = client.post(
                    "http://broker/invoke",
                    json={
                        "messages": [{"role": "user", "content": f"case {index}"}],
                        "instructions": "fresh",
                        "log_label": f"leaf_{index}",
                    },
                )
                response.raise_for_status()
                return response.json()["request_id"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            ids = list(pool.map(invoke, range(6)))
        assert len(set(ids)) == 6
        assert len(requests) == 6
        assert peak() == 2
        assert len(list(transcripts.glob("*.json"))) == 6


@pytest.mark.parametrize(
    "extra",
    [
        {"endpoint": "https://other.invalid"},
        {"tools": []},
        {"previous_response_id": "old-session"},
        {"model": "other"},
    ],
)
def test_broker_rejects_provider_overrides_and_prior_sessions(
    tmp_path, monkeypatch, extra
):
    with running_broker(tmp_path, monkeypatch) as state:
        socket_path, transcripts, requests, *_ = state
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(socket_path))
        ) as client:
            response = client.post(
                "http://broker/invoke",
                json={
                    "messages": [{"role": "user", "content": "case"}],
                    "instructions": "fresh",
                    "log_label": "guide",
                    **extra,
                },
            )
        assert response.status_code == 400
        assert requests == []
        assert list(transcripts.glob("*.json")) == []


def test_provider_error_does_not_leak_credentials_and_is_recorded(
    tmp_path, monkeypatch
):
    with running_broker(tmp_path, monkeypatch, fail=True) as state:
        socket_path, transcripts, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        client = OpenAICodexClient()
        try:
            with pytest.raises(decision_client.CodexStreamError) as error:
                client.invoke([{"role": "user", "content": "case"}])
            assert "SECRET_HOST_TOKEN" not in str(error.value)
            assert "/host/private/path" not in str(error.value)
        finally:
            client.close()
        record = json.loads(next(transcripts.glob("*.json")).read_text())
        assert record["status"] == "failed"
        assert record["error_type"] == "RuntimeError"
        assert "SECRET_HOST_TOKEN" not in json.dumps(record)


@pytest.mark.parametrize(
    "error_class", [decision_client.CodexAuthError, AuthRefreshError]
)
def test_broker_preserves_authentication_errors_without_leaks(
    tmp_path, monkeypatch, error_class, caplog
):
    with running_broker(tmp_path, monkeypatch, provider_error=error_class) as state:
        socket_path, transcripts, requests, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket_path))) as raw:
            response = raw.post(
                "http://broker/invoke",
                json={
                    "messages": [{"role": "user", "content": "case"}],
                    "instructions": "fresh",
                    "log_label": "guide",
                },
            )
        assert response.status_code == 401
        client = OpenAICodexClient()
        try:
            with pytest.raises(error_class) as error:
                client.invoke([{"role": "user", "content": "case"}])
            assert not isinstance(error.value, decision_client.TransientAPIError)
            assert client.last_total_tokens is None
        finally:
            client.close()
        assert len(requests) == 2  # One provider attempt per broker request.
        records = [json.loads(path.read_text()) for path in transcripts.glob("*.json")]
        assert len(records) == 2
        assert all(record["status"] == "failed" for record in records)
        assert all(record["error_type"] == error_class.__name__ for record in records)
        diagnostics = (
            response.text + str(error.value) + json.dumps(records) + caplog.text
        )
        assert "SECRET_HOST_TOKEN" not in diagnostics
        assert "/host/private/path" not in diagnostics


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("recover", [False, True])
def test_broker_preserves_host_refresh_outcome(tmp_path, monkeypatch, status, recover):
    with running_broker(
        tmp_path, monkeypatch, provider_status=status, recover=recover
    ) as state:
        socket_path, transcripts, requests, *_ = state
        refresh_requests = []

        def respond(request):
            refresh_requests.append(request)
            return httpx.Response(
                200,
                json={"access_token": "e30.e30.refreshed-token", "expires_in": 3600},
            )

        saved = []
        monkeypatch.setattr(
            auth, "_save_credentials", lambda creds, path: saved.append(creds)
        )
        with httpx.Client(transport=httpx.MockTransport(respond)) as refresh_http:
            monkeypatch.setattr(
                decision_client,
                "ensure_fresh_token",
                partial(auth.ensure_fresh_token, _http_client=refresh_http),
            )
            monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
            client = OpenAICodexClient()
            try:
                if recover:
                    assert (
                        client.invoke([{"role": "user", "content": "case"}])
                        == "model answer"
                    )
                    assert client.last_total_tokens == 42
                else:
                    with pytest.raises(decision_client.CodexAuthError):
                        client.invoke([{"role": "user", "content": "case"}])
            finally:
                client.close()
        assert len(requests) == 2  # Original call and one refreshed retry.
        assert len(refresh_requests) == 1
        assert saved[0].access_token == "e30.e30.refreshed-token"
        record = json.loads(next(transcripts.glob("*.json")).read_text())
        if recover:
            assert record["status"] == "completed"
        else:
            assert record["error_type"] == "CodexAuthError"
        assert "refreshed-token" not in json.dumps(record)


@pytest.mark.parametrize("expired", [False, True])
def test_broker_preserves_real_token_refresh_failure(tmp_path, monkeypatch, expired):
    with running_broker(
        tmp_path, monkeypatch, provider_status=401, expired=expired
    ) as state:
        socket_path, transcripts, requests, *_ = state
        refresh_requests = []

        def respond(request):
            refresh_requests.append(request)
            return httpx.Response(401, text="SECRET_HOST_TOKEN")

        with httpx.Client(transport=httpx.MockTransport(respond)) as refresh_http:
            monkeypatch.setattr(
                decision_client,
                "ensure_fresh_token",
                partial(auth.ensure_fresh_token, _http_client=refresh_http),
            )
            monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
            client = OpenAICodexClient()
            try:
                with pytest.raises(AuthRefreshError) as error:
                    client.invoke([{"role": "user", "content": "case"}])
                assert "SECRET_HOST_TOKEN" not in str(error.value)
            finally:
                client.close()
        assert len(refresh_requests) == 1
        assert len(requests) == (0 if expired else 1)
        record = json.loads(next(transcripts.glob("*.json")).read_text())
        assert record["error_type"] == "AuthRefreshError"
        assert "SECRET_HOST_TOKEN" not in json.dumps(record)


@pytest.mark.parametrize(
    "failure",
    [
        {"provider_error": decision_client.CodexConnectError},
        {"provider_error": decision_client.CodexDNSError},
        {"provider_error": decision_client.CodexStreamError},
        {"provider_error": ValueError},
        {"provider_status": 503},
    ],
)
def test_broker_provider_outages_remain_transient(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(decision_client, "STREAM_MAX_RETRIES", 0)
    with running_broker(tmp_path, monkeypatch, **failure) as state:
        socket_path, transcripts, requests, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        client = OpenAICodexClient()
        try:
            with pytest.raises(decision_client.CodexStreamError) as error:
                client.invoke([{"role": "user", "content": "case"}])
            assert error.value.is_retryable()
            assert "SECRET_HOST_TOKEN" not in str(error.value)
        finally:
            client.close()
        assert len(requests) == 1
        record = json.loads(next(transcripts.glob("*.json")).read_text())
        assert record["status"] == "failed"
        assert "SECRET_HOST_TOKEN" not in json.dumps(record)


@pytest.mark.parametrize(
    ("contents", "direct_error"),
    [
        (None, FileNotFoundError),
        ("SECRET_HOST_TOKEN invalid JSON", ValueError),
        ('{"access_token":"SECRET_HOST_TOKEN"}', ValueError),
        (
            '{"access_token":"a","refresh_token":"r","expires_at":"later","account_id":""}',
            ValueError,
        ),
        (
            '{"access_token":null,"refresh_token":"r","expires_at":0,"account_id":""}',
            ValueError,
        ),
        ("[]", TypeError),
        ("null", TypeError),
    ],
)
def test_broker_classifies_only_credential_loading_failures(
    tmp_path, monkeypatch, contents, direct_error, caplog
):
    credential_file = tmp_path / "SECRET_HOST_TOKEN-private" / "auth.json"
    credential_file.parent.mkdir()
    if contents is not None:
        credential_file.write_text(contents)
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    direct = OpenAICodexClient(auth_file=credential_file)
    try:
        with pytest.raises(direct_error):
            direct.invoke([{"role": "user", "content": "case"}])
    finally:
        direct.close()
    with running_broker(
        tmp_path, monkeypatch, credential_file=credential_file
    ) as state:
        socket_path, transcripts, requests, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket_path))) as raw:
            response = raw.post("http://broker/preflight", json={})
        assert response.status_code == 401
        client = OpenAICodexClient()
        try:
            with pytest.raises(decision_client.CodexAuthError) as error:
                client.invoke([{"role": "user", "content": "case"}])
            assert not error.value.is_retryable()
        finally:
            client.close()
        assert requests == []
        record = json.loads(next(transcripts.glob("*.json")).read_text())
        assert record["error_type"] == "CodexAuthError"
        diagnostics = (
            response.text + str(error.value) + json.dumps(record) + caplog.text
        )
        assert "SECRET_HOST_TOKEN" not in diagnostics
        assert str(credential_file) not in diagnostics


def test_direct_client_behavior_and_usage_remain_unchanged(monkeypatch):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    monkeypatch.setattr(
        decision_client,
        "load_codex_credentials",
        lambda path: CodexCredentials(
            "test-token", "test-refresh", 9999999999, "account"
        ),
    )
    monkeypatch.setattr(
        decision_client, "ensure_fresh_token", lambda creds, **kw: creds
    )
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=(
                'data: {"type":"response.output_text.delta","delta":"direct"}\n'
                'data: {"type":"response.completed",'
                '"response":{"usage":{"total_tokens":9}}}\n'
            ),
        )

    client = OpenAICodexClient(
        model="existing-model",
        reasoning_effort="low",
        _http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    try:
        assert client.invoke([{"role": "user", "content": "normal"}]) == "direct"
        assert client.broker_socket is None
        assert client.last_total_tokens == 9
        assert requests[0]["model"] == "existing-model"
        assert requests[0]["reasoning"] == {"effort": "low"}
    finally:
        client.close()


@pytest.mark.parametrize(
    "message",
    [
        {"role": "tool", "content": "not permitted"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": "file:///host"}],
        },
        {"role": "assistant", "content": "text", "tool_calls": []},
    ],
)
def test_broker_rejects_nontext_and_native_tool_messages(
    tmp_path, monkeypatch, message
):
    with running_broker(tmp_path, monkeypatch) as state:
        socket_path, _, requests, *_ = state
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(socket_path))
        ) as client:
            response = client.post(
                "http://broker/invoke",
                json={
                    "messages": [message],
                    "instructions": "fresh",
                    "log_label": "guide",
                },
            )
        assert response.status_code == 400
        assert requests == []


def test_transcripts_cannot_be_inside_mounted_socket_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    with pytest.raises(ValueError, match="outside the mounted socket directory"):
        BrokerServer(tmp_path / "model.sock", tmp_path / "transcripts")
    assert not (tmp_path / "model.sock").exists()


def test_broker_auth_failure_is_preflight_issue_without_credential_leak(
    tmp_path, monkeypatch
):
    with running_broker(tmp_path, monkeypatch, auth_fail=True) as state:
        socket_path, _, requests, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(socket_path))
        client = OpenAICodexClient()
        try:
            with httpx.Client(
                transport=httpx.HTTPTransport(uds=str(socket_path))
            ) as raw:
                assert (
                    raw.post(
                        "http://broker/preflight", json={"auth_file": "/host"}
                    ).status_code
                    == 400
                )
                response = raw.post("http://broker/preflight", json={})
                assert response.status_code == 401
                assert "SECRET_HOST_TOKEN" not in response.text
                assert "/host/auth.json" not in response.text
            issues = preflight._auth_issues(client)
            assert len(issues) == 1
            assert issues[0].check == "codex_auth"
            assert requests == []
        finally:
            client.close()


def test_unavailable_broker_is_retryable_without_direct_network_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("P1_BROKER_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.setattr(
        decision_client,
        "load_codex_credentials",
        lambda path: pytest.fail(
            "broker failure must never fall back to host credentials"
        ),
    )
    client = OpenAICodexClient()
    try:
        with pytest.raises(decision_client.CodexConnectError):
            client.invoke([{"role": "user", "content": "case"}])
    finally:
        client.close()


@pytest.mark.parametrize(
    "options",
    [
        {"model": "gpt-6.2-astra"},
        {"model": decision_client.DEFAULT_CODEX_MODEL},
        {"model": "gpt-6.2-sol", "reasoning_effort": "low"},
    ],
)
def test_reject_conflicting_broker_identity_before_connect(monkeypatch, options):
    monkeypatch.setenv("P1_BROKER_SOCKET", "/unused")
    with pytest.raises(ValueError, match="broker"):
        OpenAICodexClient(**options)


@pytest.mark.parametrize("disconnect", [True, False])
def test_broker_disconnect_or_identity_drift(monkeypatch, disconnect):
    monkeypatch.setenv("P1_BROKER_SOCKET", "/unused")

    def post(*args, **kwargs):
        if disconnect:
            raise httpx.RemoteProtocolError("peer closed")
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://broker/invoke"),
            json={"model": "gpt-6.2-sol", "reasoning_effort": "low", "content": "ok"},
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    client = OpenAICodexClient("gpt-6.2-sol", reasoning_effort="high")
    try:
        with pytest.raises(
            decision_client.CodexConnectError if disconnect else ValueError
        ):
            client.invoke([{"role": "user", "content": "case"}])
        assert client.last_total_tokens is None
    finally:
        client.close()


def test_run_limits_survive_restart_and_refuse_before_provider(tmp_path, monkeypatch):
    payload = {
        "messages": [{"role": "user", "content": "case"}],
        "instructions": "fresh",
        "log_label": "test",
    }
    for count, size, status in [(1, 8192, 200), (1, 8192, 429), (2, 1024, 429)]:
        with running_broker(
            tmp_path,
            monkeypatch,
            max_requests=count,
            max_transcript_bytes=size,
        ) as state:
            path, transcripts, requests, *_ = state
            with httpx.Client(transport=httpx.HTTPTransport(uds=str(path))) as raw:
                assert (
                    raw.post("http://broker/invoke", json=payload).status_code == status
                )
            assert len(requests) == int(status == 200)
            assert len(list(transcripts.iterdir())) == 1


def test_admission_precedes_header_parsing_and_close_drains_workers(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    path = tmp_path / "broker" / "model.sock"
    transcripts = tmp_path / "transcripts"
    started = threading.Event()
    release = threading.Event()
    entered = []
    setup = p1_model_broker._Handler.setup

    def record_setup(handler):
        setup(handler)
        entered.append(handler.connection.gettimeout())

    monkeypatch.setattr(p1_model_broker._Handler, "setup", record_setup)

    def provider_invoke(self, *args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return "done"

    monkeypatch.setattr(OpenAICodexClient, "invoke", provider_invoke)
    server = BrokerServer(path, transcripts, max_concurrent=1)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,))
    thread.start()

    def invoke():
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(path))) as raw:
            return raw.post(
                "http://broker/invoke",
                json={
                    "messages": [{"role": "user", "content": "case"}],
                    "instructions": "fresh",
                    "log_label": "one",
                },
            )

    def stop():
        server.shutdown()
        server.server_close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(invoke)
        closing = None
        try:
            assert started.wait(timeout=3)
            with socket.socket(socket.AF_UNIX) as queued:
                queued.connect(str(path))
                time.sleep(0.1)
                assert entered == [30]
                assert len(list(transcripts.glob("*.json"))) == 1
            closing = pool.submit(stop)
            time.sleep(0.1)
            assert not closing.done()
        finally:
            release.set()
            if closing is None:
                stop()
            else:
                closing.result(timeout=2)
            thread.join(timeout=2)
        assert task.result().json()["content"] == "done"
    assert (
        json.loads(next(transcripts.glob("*.json")).read_text())["status"]
        == "completed"
    )


@pytest.mark.parametrize("expired", [True, False])
def test_concurrent_host_calls_share_one_refresh(tmp_path, monkeypatch, expired):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    path = tmp_path / "host" / "auth.json"
    auth._save_credentials(
        CodexCredentials("old", "r", 0 if expired else 9999999999, "acct"), path
    )
    rejected = threading.Barrier(2)
    exchanges = []

    def provider(request):
        if request.headers["authorization"] == "Bearer old":
            rejected.wait(timeout=2)
            return httpx.Response(401)
        assert request.headers["authorization"] == "Bearer e30.e30.new"
        return httpx.Response(
            200,
            text='data: {"type":"response.output_text.delta","delta":"done"}\ndata: [DONE]\n',
        )

    def refresh(request):
        exchanges.append(request)
        time.sleep(0.05)
        return httpx.Response(
            200, json={"access_token": "e30.e30.new", "refresh_token": "new"}
        )

    def invoke(_):
        client = OpenAICodexClient(
            auth_file=path,
            _credential_loader=p1_model_broker._load_host_credentials,
            _http_client=httpx.Client(transport=httpx.MockTransport(provider)),
        )
        try:
            return client.invoke([{"role": "user", "content": "case"}])
        finally:
            client.close()

    with httpx.Client(transport=httpx.MockTransport(refresh)) as refresh_http:
        monkeypatch.setattr(
            decision_client,
            "ensure_fresh_token",
            partial(auth.ensure_fresh_token, _http_client=refresh_http),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(invoke, range(2))) == ["done", "done"]
    assert len(exchanges) == 1
    assert auth.load_codex_credentials(path).refresh_token == "new"
    assert path.stat().st_mode & 0o777 == 0o600


def test_oversize_provider_answer_settles_inside_transcript_budget(
    tmp_path, monkeypatch
):
    with running_broker(
        tmp_path, monkeypatch, max_transcript_bytes=8192, answer="x" * 10000
    ) as state:
        path, transcripts, requests, *_ = state
        monkeypatch.setenv("P1_BROKER_SOCKET", str(path))
        client = OpenAICodexClient()
        try:
            with pytest.raises(decision_client.CodexStreamError):
                client.invoke([{"role": "user", "content": "case"}])
        finally:
            client.close()
        assert len(requests) == 1
        (record_path,) = transcripts.iterdir()
        assert record_path.stat().st_size < 8192
        record = json.loads(record_path.read_text())
        assert record["status"] == "failed"
        assert record["error_type"] == "TranscriptLimitExceeded"
        assert record["usage"] == {"total_tokens": 42}
        assert "content" not in record


@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_credential_publication_failure_preserves_previous_file(
    tmp_path, monkeypatch, error_type
):
    path = tmp_path / "host" / "auth.json"
    previous = CodexCredentials("previous", "before", 0, "test")
    auth._save_credentials(previous, path)

    def fail_replace(source, destination):
        assert destination == path
        assert source != str(path)
        raise error_type

    monkeypatch.setattr(auth.os, "replace", fail_replace)
    with pytest.raises(error_type):
        auth._save_credentials(CodexCredentials("updated", "after", 1, "test"), path)
    assert auth.load_codex_credentials(path) == previous
    assert list(path.parent.iterdir()) == [path]


def test_exclusive_run_owner_and_pending_records_count_on_restart(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("P1_BROKER_SOCKET", raising=False)
    path = tmp_path / "broker" / "model.sock"
    transcripts = tmp_path / "host-transcripts"
    with BrokerServer(path, transcripts):
        with pytest.raises(BlockingIOError):
            BrokerServer(path.with_name("other.sock"), transcripts)
        assert path.exists()
    (transcripts / "old.pending").write_text("partial")
    with running_broker(tmp_path, monkeypatch, max_requests=1) as state:
        path, _, requests, *_ = state
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(path))) as raw:
            response = raw.post(
                "http://broker/invoke",
                json={
                    "messages": [{"role": "user", "content": "case"}],
                    "instructions": "fresh",
                    "log_label": "one",
                },
            )
        assert response.status_code == 429
        assert not requests
        assert (transcripts / "old.pending").read_text() == "partial"
