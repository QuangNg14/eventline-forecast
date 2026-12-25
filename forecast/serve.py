"""Serve one saved model over one snapshot: the same forecasts as the backtest, over HTTP."""

import hashlib
import json
import re
import signal
import socket
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from .history import HOUR, History
from .intervals import BASELINES, Intervals, issue
from .model import Model

ROUTES = ("/forecast", "/healthz", "/readyz", "/metrics")
BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.1, 1.0)


class BadRequest(Exception):
    """The client's mistake; its message is the 400 body."""


def log(event: str, **fields: object) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    sys.stderr.write(json.dumps({"time": now, "event": event, **fields}) + "\n")


def query_time(query: str) -> int:
    values = parse_qs(query, keep_blank_values=True)
    if values.keys() != {"at"} or len(values["at"]) != 1 or not re.fullmatch(r"[0-9]{1,12}", values["at"][0]):
        raise BadRequest("expected exactly one query parameter: at=UNIX_SECONDS")
    return int(values["at"][0])


@dataclass(frozen=True)
class Service:
    history: History
    model: Model
    version: str
    intervals: Intervals | None
    clock: int | None  # None means the wall clock.
    max_staleness_s: int

    @classmethod
    def load(cls, events: Path, model_path: Path, calibration_hours: int, coverage: int,
             clock: int | None, max_staleness_s: int) -> "Service":
        if calibration_hours < 1 or max_staleness_s < 0:
            raise ValueError("calibration hours must be positive and the staleness limit nonnegative")
        history, model = History.load(events), Model.load(model_path)
        version = "sha256:" + hashlib.sha256(model_path.read_bytes()).hexdigest()
        service = cls(history, model, version, None, clock, max_staleness_s)
        issue(model, None, history, service.last_origin)  # Fail now if the two files do not fit together.
        calibrated = model.training_cutoff + calibration_hours * HOUR
        if calibrated > history.through:
            return service
        return replace(service, intervals=Intervals.calibrate(model, history, calibrated, coverage))

    @property
    def last_origin(self) -> int:
        return min(self.history.end, self.history.through) // HOUR * HOUR

    def forecast(self, at: int) -> dict:
        first, last = self.model.training_cutoff, self.last_origin
        if at % HOUR or not first <= at <= last:
            raise BadRequest(f"at must be a whole UTC hour from {first} (model cutoff) to {last} (end of snapshot)")
        row = issue(self.model, self.intervals, self.history, at)
        interval = None
        if self.intervals and row["lower"] is not None:
            interval = {"lower": row["lower"], "upper": row["upper"],
                        "nominal_coverage": self.intervals.coverage / 100}
        return {
            "at": at, "target_end": row["target_end"], "forecast": row["prediction"], "interval": interval,
            "baseline": {name: row[field] for name, field in BASELINES.items()},
            "model_version": self.version,
        }

    def readiness(self, at: int | None) -> tuple[int, dict]:
        """Compare the snapshot's watermark, not its last event: a quiet hour is a real zero, not staleness."""
        now = at if at is not None else self.clock if self.clock is not None else int(time.time())
        age = max(0, now - self.history.through)
        ready = age <= self.max_staleness_s
        return 200 if ready else 503, {
            "ready": ready, "clock": now, "observed_through": self.history.through,
            "age_s": age, "max_staleness_s": self.max_staleness_s,
        }


class Metrics:
    """Counters behind one lock. Labels come from fixed sets, so clients cannot create new series."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: Counter[tuple[str, int]] = Counter()
        self.forecasts: Counter[str] = Counter({"true": 0, "false": 0})
        self.buckets = [0] * len(BUCKETS)
        self.seconds = 0.0

    def count_request(self, route: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[route, status] += 1
            self.seconds += seconds
            for i, bound in enumerate(BUCKETS):
                self.buckets[i] += seconds <= bound

    def count_forecast(self, with_interval: bool) -> None:
        with self.lock:
            self.forecasts["true" if with_interval else "false"] += 1

    def render(self, service: Service) -> str:
        with self.lock:
            total = sum(self.requests.values())
            lines = ["# HELP eventline_http_requests_total Replies sent, by route and status.",
                     "# TYPE eventline_http_requests_total counter"]
            lines += [f'eventline_http_requests_total{{route="{route}",status="{status}"}} {n}'
                      for (route, status), n in sorted(self.requests.items())]
            lines += ["# HELP eventline_http_request_duration_seconds Time from connection to reply.",
                      "# TYPE eventline_http_request_duration_seconds histogram"]
            lines += [f'eventline_http_request_duration_seconds_bucket{{le="{bound}"}} {n}'
                      for bound, n in zip((*BUCKETS, "+Inf"), (*self.buckets, total), strict=True)]
            lines += [f"eventline_http_request_duration_seconds_sum {self.seconds}",
                      f"eventline_http_request_duration_seconds_count {total}",
                      "# HELP eventline_forecasts_total Forecasts issued, by whether an interval was available.",
                      "# TYPE eventline_forecasts_total counter"]
            lines += [f'eventline_forecasts_total{{interval="{k}"}} {n}' for k, n in sorted(self.forecasts.items())]
        lines += ["# HELP eventline_observed_through_seconds Watermark of the loaded snapshot, Unix time.",
                  "# TYPE eventline_observed_through_seconds gauge",
                  f"eventline_observed_through_seconds {service.history.through}",
                  "# HELP eventline_model_info The loaded model file.",
                  "# TYPE eventline_model_info gauge",
                  f'eventline_model_info{{version="{service.version}"}} 1']
        return "\n".join(lines) + "\n"


class Server(ThreadingHTTPServer):
    daemon_threads = False  # server_close() then waits for requests in progress.
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], service: Service, timeout_s: float) -> None:
        super().__init__(address, Handler)
        self.service, self.timeout_s, self.metrics = service, timeout_s, Metrics()

    def handle_error(self, request: object, client_address: object) -> None:
        log("connection_error", error=repr(sys.exc_info()[1]))


class Handler(BaseHTTPRequestHandler):
    server: Server
    default_request_version = "HTTP/1.0"  # The inherited HTTP/0.9 would send errors without a status line.
    wbufsize = -1  # One write per reply, so headers and body do not wait on each other.

    def handle(self) -> None:
        """Bound the whole read: a per-read timeout would let one byte at a time hold a thread forever."""
        self.started, self.expired = time.perf_counter(), False
        self.command, self.path = "", ""
        timer = threading.Timer(self.server.timeout_s, self.expire)
        timer.start()
        try:
            super().handle()
        finally:
            timer.cancel()

    def expire(self) -> None:
        self.expired = True
        try:
            self.connection.shutdown(socket.SHUT_RD)  # A blocked read now returns; the reply can still be sent.
        except OSError:
            pass  # The client left first.

    def parse_request(self) -> bool:
        parsed = super().parse_request()
        if parsed and self.expired:  # What arrived was cut short, even if it happens to parse.
            self.reply(408, {"error": "request not received in time"})
            return False
        return parsed

    def do_GET(self) -> None:
        self.reply(*self.answer())

    def do_POST(self) -> None:
        self.reply(405, {"error": "only GET is supported"})

    do_HEAD = do_PUT = do_PATCH = do_DELETE = do_POST

    def answer(self) -> tuple[int, dict | str]:
        route, _, query = self.path.partition("?")
        service, metrics = self.server.service, self.server.metrics
        try:
            if route == "/forecast":
                body = service.forecast(query_time(query))
                metrics.count_forecast(body["interval"] is not None)
                return 200, body
            if route == "/readyz":
                return service.readiness(query_time(query) if query else None)
            if route == "/healthz":
                return 200, {"status": "ok"}
            if route == "/metrics":
                return 200, metrics.render(service)
            return 404, {"error": "unknown path", "paths": ROUTES}
        except BadRequest as exc:
            return 400, {"error": str(exc)}
        except Exception as exc:  # A defect here: log the reason, keep it out of the reply.
            log("internal_error", target=self.path[:200], error=repr(exc))
            return 500, {"error": "internal error"}

    def reply(self, status: int, body: dict | str) -> None:
        text = body if isinstance(body, str) else json.dumps(body, sort_keys=True, allow_nan=False) + "\n"
        payload = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8" if isinstance(body, str)
                         else "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if status == 405:
            self.send_header("Allow", "GET")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Requests the standard library rejects before do_GET, answered like every other error."""
        self.reply(int(code), {"error": message or "bad request"})

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """send_response calls this once for every reply, so nothing is sent uncounted or unlogged."""
        seconds, route = time.perf_counter() - self.started, self.path.partition("?")[0]
        self.server.metrics.count_request(route if route in ROUTES else "other", int(code), seconds)
        log("request", method=self.command, target=self.path[:200], status=int(code),
            duration_ms=round(seconds * 1000, 3))


def serve(service: Service, host: str, port: int, timeout_s: float) -> None:
    if timeout_s <= 0:
        raise ValueError("request timeout must be positive")
    with Server((host, port), service, timeout_s) as server:
        def stop(signum: int, frame: object) -> None:
            # shutdown() waits for serve_forever, which this thread is running, so another must call it.
            threading.Thread(target=server.shutdown).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        log("listening", host=host, port=server.server_address[1], model_version=service.version,
            observed_through=service.history.through, intervals=service.intervals is not None)
        server.serve_forever()
    log("stopped")  # Leaving the block closed the socket and finished requests in progress.
