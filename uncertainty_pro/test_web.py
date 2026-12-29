import http.client
import json
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest
from uncertainty_pro.web import make_handler


@pytest.fixture
def server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("test-token"))
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    yield server
    server.shutdown()
    worker.join()
    server.server_close()


def request(server, method, path, payload=None, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    body = None if payload is None else json.dumps(payload)
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    status, raw = response.status, response.read()
    conn.close()
    return status, raw


def headers(server):
    return {"Origin": f"http://127.0.0.1:{server.server_port}",
            "X-Local-Token": "test-token", "Content-Type": "application/json"}


def test_page_and_calculation(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"test-token" in page
    payload = {"expression": "x*x", "variables": ["x=0+/-1"], "samples": 100, "seed": 5}
    status, raw = request(server, "POST", "/calculate", payload, **headers(server))
    data = json.loads(raw)
    assert status == 200 and data["standard_uncertainty"] == 0
    assert data["monte_carlo"]["standard_deviation"] > 0
    assert data["warnings"]


def test_web_rejects_untrusted_origin_and_invalid_input(server):
    payload = {"expression": "x", "variables": ["x=1+/-1"]}
    bad = headers(server)
    bad["Origin"] = "https://example.com"
    assert request(server, "POST", "/calculate", payload, **bad)[0] == 403
    bad = headers(server)
    bad["X-Local-Token"] = "incorrect"
    assert request(server, "POST", "/calculate", payload, **bad)[0] == 403
    payload["samples"] = 5001
    status, raw = request(server, "POST", "/calculate", payload, **headers(server))
    assert status == 400 and b"5000" in raw
    payload.update(expression="__import__('os')", samples=None)
    assert request(server, "POST", "/calculate", payload, **headers(server))[0] == 400
    payload.update(expression="1e-999*x")
    status, raw = request(server, "POST", "/calculate", payload, **headers(server))
    assert status == 400 and b"underflow" in raw
