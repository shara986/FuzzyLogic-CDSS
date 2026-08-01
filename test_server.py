"""
Self-contained smoke test for the web frontend.
Starts the CDSS server in a thread and exercises the endpoints.
Run:  python test_server.py
"""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from web_server import CDSSHandler

server = ThreadingHTTPServer(("127.0.0.1", 8000), CDSSHandler)
thread = threading.Thread(target=server.serve_forever, daemon=True)


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read()


def post(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        # urllib raises on non-2xx responses; return status + body.
        return e.code, e.read()


def main():
    thread.start()
    base = "http://localhost:8000"

    # 1. Static index page
    status, body = get(base + "/")
    print(f"[GET  /]            status={status} bytes={len(body)}")
    assert status == 200 and b"Fuzzy Logic Clinical Decision Support" in body

    # 2. Static assets
    for asset in ["style.css", "app.js"]:
        status, body = get(base + "/" + asset)
        print(f"[GET  /{asset}]    status={status} bytes={len(body)}")
        assert status == 200

    # 3. Membership schema API
    status, body = get(base + "/api/memberships")
    schema = json.loads(body)
    print(f"[GET  /api/memberships] status={status} vars={list(schema['variables'].keys())}")
    assert status == 200 and set(schema["variables"].keys()) >= {"hr", "bp", "spo2", "risk"}

    # 4. Evaluate API - healthy patient
    status, body = post(base + "/api/evaluate", {"hr": 75, "bp": 120, "spo2": 98})
    data = json.loads(body)
    print(f"[POST /api/evaluate] status={status} score={data['score']} risk={data['risk_class']} "
          f"reasons={data['reasons']}")
    assert status == 200 and data["risk_class"] == "LOW"

    # 5. Evaluate API - high-risk patient
    status, body = post(base + "/api/evaluate", {"hr": 150, "bp": 185, "spo2": 82})
    data = json.loads(body)
    print(f"[POST /api/evaluate] status={status} score={data['score']} risk={data['risk_class']} "
          f"reasons={data['reasons']}")
    assert status == 200 and data["risk_class"] == "HIGH"

    # 6. Evaluate API - bad input -> 400
    status, body = post(base + "/api/evaluate", {"hr": "abc"})
    print(f"[POST /api/evaluate] bad input -> status={status}")
    assert status == 400

    server.shutdown()
    print("\nALL WEB SERVER TESTS PASSED")


if __name__ == "__main__":
    main()

