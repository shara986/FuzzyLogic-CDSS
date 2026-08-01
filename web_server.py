"""
====================================================================
 Web Server / Frontend for the Fuzzy Logic CDSS
====================================================================
 A dependency-free web frontend built on Python's standard library
 (http.server). It serves a static HTML/JS/CSS UI and exposes a small
 JSON API that reuses the fuzzy engine from fuzzy_cdss.py.

 Endpoints:
   GET  /                  -> serves static/index.html
   GET  /<file>            -> serves any file in static/ (css, js, png)
   GET  /api/memberships   -> JSON describing the fuzzy variables/terms
   POST /api/evaluate      -> { "hr": 75, "bp": 120, "spo2": 98 }
                              returns { score, risk_class, reasons,
                                        memberships }
 Run:
   python web_server.py
 then open http://localhost:8000
====================================================================
"""

import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# Absolute base directory = project root (parent of this script's folder).
# This makes file serving independent of the process's current working
# directory, which may not be the project folder when launched externally.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Reuse the fuzzy engine (imports numpy; matplotlib is optional).
from fuzzy_cdss import (
    VARIABLES,
    RISK_MF,
    INPUT_NAMES,
    fuzzify_patient,
    infer,
    defuzzify,
    classify,
    build_reasons,
)

PORT = 8000


def get_membership_schema():
    """
    Return a JSON-friendly description of every variable and its
    linguistic terms (shape + parameters) so the frontend can render
    live membership bars and understand the fuzzy model.
    """
    schema = {}
    for var, terms in VARIABLES.items():
        schema[var] = {
            "display_name": INPUT_NAMES[var],
            "terms": {term: {"shape": fn, "params": list(p)}
                      for term, (fn, p) in terms.items()},
        }
    schema["risk"] = {
        "display_name": "Risk",
        "terms": {term: {"shape": fn, "params": list(p)}
                  for term, (fn, p) in RISK_MF.items()},
    }
    return schema


class CDSSHandler(SimpleHTTPRequestHandler):
    """Serves static assets and the JSON API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    # -- helpers ----------------------------------------------------
    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # -- routes -----------------------------------------------------
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.path = "/index.html"
            return super().do_GET()
        if path == "/api/memberships":
            self._send_json({"variables": get_membership_schema()})
            return
        # Plot PNGs are generated in the PROJECT ROOT by fuzzy_cdss.py,
        # not in static/. Serve them from the parent directory so the
        # browser can actually load the membership-function plots.
        if path.endswith(".png"):
            self.path = path
            old_dir = self.directory
            self.directory = BASE_DIR
            try:
                return super().do_GET()
            finally:
                self.directory = old_dir
        # Everything else falls through to static file serving.
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/evaluate":
            data = self._read_body()
            try:
                hr = float(data["hr"])
                bp = float(data["bp"])
                spo2 = float(data["spo2"])
            except (KeyError, TypeError, ValueError):
                self._send_json(
                    {"error": "Provide numeric 'hr', 'bp' and 'spo2'."},
                    status=400,
                )
                return

            # Run the full fuzzy pipeline (same logic as the CLI).
            fuzzy_inputs = fuzzify_patient(hr, bp, spo2)
            aggregated = infer(fuzzy_inputs)
            score = defuzzify(aggregated)
            risk_class = classify(score)
            reasons = build_reasons(fuzzy_inputs, hr, bp, spo2)

            # Convert numpy values to plain Python floats for JSON.
            memberships = {
                var: {term: float(deg) for term, deg in terms.items()}
                for var, terms in fuzzy_inputs.items()
            }

            self._send_json({
                "score": round(float(score), 2),
                "risk_class": risk_class,
                "reasons": reasons,
                "memberships": memberships,
            })
            return

        self._send_json({"error": "Not found."}, status=404)

    def log_message(self, fmt, *args):
        # Keep the console quiet unless verbose output is requested.
        if "--verbose" in sys.argv:
            super().log_message(fmt, *args)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), CDSSHandler)
    print("=" * 55)
    print(" Fuzzy Logic CDSS - Web Frontend")
    print(f" Serving on http://localhost:{PORT}")
    print(" Press Ctrl+C to stop.")
    print("=" * 55)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()

