"""HTTP plumbing for module 1a: API key, data directory, key redaction, one session per batch.

Method
  * The API key is read only from the environment variable ``OFS3_GSV_API_KEY`` or from a
    ``.env.local`` or ``.env`` file (never committed, see ``.gitignore``). It is not printed, written to a sidecar or
    ledger, or kept inside an error message: every message that may carry a request URL goes through
    :func:`redact` first (Street View Static API, Request and Response page: the key travels as the ``key=``
    query parameter, so any URL-bearing exception text contains it). Logging: urllib3
    logs the full request URL at DEBUG, so :class:`RedactFilter` is installed on the ``urllib3`` and
    ``requests`` loggers when this module is imported and again by :func:`make_session`; it redacts ``key=`` and
    ``signature=`` in the message, its arguments and any traceback text. Not covered: ``http.client`` debug
    output (``debuglevel`` prints straight to stdout), loggers of other libraries, and a caller who attaches a
    handler to a logger this module does not know.
  * ``make_session`` builds ONE session object per batch, and that object hands every worker THREAD its own
    ``requests.Session`` (own adapter, own ``truststore.SSLContext``), created on first use and reused for the
    rest of the batch (connection pool reuse inside each worker). Why (live TLS probes,
    truststore 0.10.4, requests 2.34.2, urllib3 2.6.3): with ONE session and ONE context shared by 8 threads, expired.badssl.com was
    ACCEPTED 16 of 16, self-signed.badssl.com 9 of 16, untrusted-root.badssl.com 13 of 16, and some genuine
    Google handshakes failed with CERTIFICATE_VERIFY_FAILED. Cause [Likely]: truststore switches the inner
    ``ssl.SSLContext`` verify mode (CERT_NONE) around each handshake and verifies against the OS store
    afterwards, so a context shared by threads races (fail open, or fail closed against certifi). Requests
    also documents no thread safety for ``Session``. One session per thread: four bad hosts refused 20 of 20
    each, Google accepted 80 of 80, 0 warnings (measured in the same probe). A lock around the handshake was measured
    too and is not enough (fail open closed, but 5 of 100 genuine Google calls still failed).
    A session passed in by a caller (the tests inject fakes) is used as given: it is not real TLS.
  * TLS verification stays
    ON. On machines whose antivirus re-signs HTTPS, the optional ``truststore`` package points verification at
    the operating system store for this session only; ``truststore.inject_into_ssl()`` is deliberately not
    used because its documentation says it must not be called by libraries (it patches ``ssl`` process wide).
  * ``SSLKEYLOGFILE`` is removed from the process environment before the SSL context is built: the calls run
    in process, so a key-log file (a named pipe on some machines) would hang the TLS handshake.

What it never does: retry paid requests (that is ``streetview.fetch``, which counts every attempt), choose
view parameters, or disable certificate verification.

References
  Google Maps Platform, Street View Static API, Request and Response page, accessed 2026-10-24.
  Google Maps Platform, Street View Static API, Image Metadata page, accessed 2026-10-24.
  Google Maps Platform, Street View Static API, Usage and Billing page, accessed 2026-10-24.
  Documentation of the ``truststore`` package (``inject_into_ssl`` is not for use by libraries) and of
  ``huggingface_hub`` (``set_client_factory``).
"""
import logging
import os
import re
import threading
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

from .. import config

log = logging.getLogger(__name__)

_KEY_QUERY = re.compile(r"((?:key|signature)=)[^&\s)'\"]+", re.IGNORECASE)
_MAX_DETAIL = 200


def redact(text, api_key=None):
    """Return ``text`` with every ``key=...`` / ``signature=...`` query value and the literal key replaced by ``REDACTED``."""
    out = _KEY_QUERY.sub(r"\1REDACTED", str(text))
    if api_key:
        out = out.replace(api_key, "REDACTED")
    return out


class RedactFilter(logging.Filter):
    """Logging filter that redacts ``key=`` and ``signature=`` values from a record.

    A filter on a logger only sees records logged on that very logger, not records propagated from children, so
    :func:`install_log_redaction` attaches one to every urllib3 / requests logger that can print a request URL.
    """

    def filter(self, record):
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - a malformed record is still redacted from its raw message
            text = str(record.msg)
        clean = redact(text)
        if clean != text:
            record.msg, record.args = clean, ()
        if record.exc_info and not record.exc_text:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


_REDACTED_LOGGERS = ("urllib3", "urllib3.connectionpool", "urllib3.connection", "urllib3.poolmanager",
                     "urllib3.response", "urllib3.util.retry", "requests", "requests.packages.urllib3")


def install_log_redaction():
    """Attach one :class:`RedactFilter` to each logger in ``_REDACTED_LOGGERS`` (idempotent)."""
    for name in _REDACTED_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(f, RedactFilter) for f in logger.filters):
            logger.addFilter(RedactFilter())


install_log_redaction()


def describe_error(exc, api_key=None):
    """Short, key-free description of an exception: class name and the redacted, truncated message."""
    return f"{type(exc).__name__}: {redact(exc, api_key)[:_MAX_DETAIL]}"


def load_env_file(path):
    """Parse a ``KEY=VALUE`` file (comments and blank lines ignored). Returns a dict; missing file gives {}."""
    values = {}
    path = Path(path)
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        values[name.strip()] = value.strip().strip("'\"")
    return values


def _env_file_candidates():
    # The working directory first, then the repository root (parent of this package folder); ``.env.local`` before ``.env``.
    roots = [Path.cwd(), Path(__file__).resolve().parent.parent]
    return [root / name for name in (config.ENV_FILE_NAME, ".env") for root in roots]


def get_api_key(env=None):
    """API key from the environment, else from ``.env.local`` then ``.env`` (working directory first, then the
    repository root); ``None`` when none holds one."""
    env = os.environ if env is None else env
    value = env.get(config.ENV_API_KEY, "")
    if value:
        return value
    for candidate in _env_file_candidates():
        value = load_env_file(candidate).get(config.ENV_API_KEY, "")
        if value:
            return value
    return None


def require_api_key(api_key=None):
    """Return ``api_key`` or the resolved key; raise ``ValueError`` (no key in the message) when absent."""
    key = api_key or get_api_key()
    if not key:
        raise ValueError(f"no API key: set {config.ENV_API_KEY} or fill it in {config.ENV_FILE_NAME}")
    return key


def cli_api_key():
    """The key for a command line entry point: on a missing key, stop with one plain line instead of a traceback.

    ``SystemExit`` with a text prints it to stderr and exits with status 1. The key itself is never printed.
    """
    try:
        return require_api_key()
    except ValueError as exc:
        raise SystemExit(f"ofs3: {exc} (copy .env.local.example to {config.ENV_FILE_NAME}; README, "
                         f"\"Install and quick start\")") from None


def get_data_dir(explicit=None, env=None):
    """Directory for images, sidecars and the ledger, created if missing. Never a default inside the repository.

    Resolution order: ``explicit``, the environment variable, then the same ``.env.local`` / ``.env`` files as the key.
    """
    env = os.environ if env is None else env
    value = explicit or env.get(config.ENV_DATA_DIR, "")
    if not value:
        for candidate in _env_file_candidates():
            value = load_env_file(candidate).get(config.ENV_DATA_DIR, "")
            if value:
                break
    if not value:
        raise ValueError(f"no data directory: set {config.ENV_DATA_DIR} or pass it explicitly")
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def backoff_seconds(factor, retry_number):
    """Sleep before retry number ``n`` (n >= 1): ``factor * 2 ** (n - 1)``, 0 when ``factor`` is 0.

    The exponential law of urllib3's ``Retry`` backoff (config ``retry_backoff_factor``), applied from the FIRST
    retry: with factor 1 the sleeps are 1, 2, 4, 8, 16 s. urllib3 2.x itself does not sleep before the first retry.
    """
    return float(factor) * (2 ** (retry_number - 1)) if factor else 0.0


class _TruststoreAdapter(HTTPAdapter):
    """Mount point that hands a truststore SSL context to urllib3 for this session only."""

    def __init__(self, ssl_context, **kwargs):
        self._ssl_context = ssl_context
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = self._ssl_context
        super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        kwargs["ssl_context"] = self._ssl_context
        return super().proxy_manager_for(*args, **kwargs)


def _default_context_factory():
    """Return a zero-argument factory of truststore contexts, or ``None`` (certifi fallback, alert printed at each call)."""
    try:
        import ssl
        import truststore
    except ImportError:
        print("[FALLBACK ALERT] truststore not installed: TLS is verified against the certifi bundle, which fails "
              "where an antivirus or proxy re-signs HTTPS (truststore is a dependency of the package: reinstall it)")
        return None
    return lambda: truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


_hub_trust_installed = False
_hub_trust_lock = threading.Lock()


def install_hub_trust_store():
    """Make the Hugging Face Hub client verify TLS against the operating system store, once per process.

    ``transformers`` downloads the Hub models through ``huggingface_hub``, whose ``httpx`` client verifies against
    certifi by default; where an antivirus or a proxy re-signs HTTPS that fails with CERTIFICATE_VERIFY_FAILED
    (measured on a clean cache). ``huggingface_hub.set_client_factory`` is the library's documented hook
    for "custom proxy or certifications"; the factory below is its default client (request hook, redirects, no
    timeout) with ``verify`` set to a truststore context. Only that client changes: ``ssl`` is not patched
    (``truststore.inject_into_ssl()`` stays unused, see the module docstring). The hook name comes from a private
    module of huggingface_hub, so a missing name falls back to the default client with a ``[FALLBACK ALERT]``.
    Returns True when the trust store client is in place.
    """
    global _hub_trust_installed
    with _hub_trust_lock:
        if _hub_trust_installed:
            return True
        factory = _default_context_factory()
        if factory is None:
            return False
        try:
            import httpx
            from huggingface_hub import set_client_factory
            from huggingface_hub.utils._http import hf_request_event_hook
        except ImportError as exc:
            print("[FALLBACK ALERT] Hugging Face Hub client left on certifi (%s): the model download fails where "
                  "an antivirus or proxy re-signs HTTPS" % exc)
            return False
        set_client_factory(lambda: httpx.Client(event_hooks={"request": [hf_request_event_hook]},
                                                follow_redirects=True, timeout=None, verify=factory()))
        _hub_trust_installed = True
        return True


def _build_session(context_factory):
    """One real ``requests.Session`` with its OWN adapter and its OWN TLS context (never shared with a thread)."""
    session = requests.Session()
    if context_factory is None:
        adapter = HTTPAdapter(pool_connections=1, pool_maxsize=1)
    else:
        adapter = _TruststoreAdapter(context_factory(), pool_connections=1, pool_maxsize=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class ThreadSessions:
    """Session-like object giving each calling thread its own ``requests.Session``.

    Same call surface the acquisition code uses (``get``, ``request``, ``verify``, ``close``). The first call of a
    thread builds that thread's session (own adapter, own TLS context); later calls of the same thread reuse it,
    so connections are pooled per worker for the whole batch. The pool size of each thread session is 1: one
    thread holds at most one connection at a time.
    """

    def __init__(self, context_factory):
        self._context_factory = context_factory
        self._local = threading.local()
        self._all = []
        self._lock = threading.Lock()

    def _mine(self):
        session = getattr(self._local, "session", None)
        if session is None:
            session = _build_session(self._context_factory)
            self._local.session = session
            with self._lock:
                ended = [s for th, s in self._all if not th.is_alive()]
                self._all = [(th, s) for th, s in self._all if th.is_alive()]
                self._all.append((threading.current_thread(), session))
            for s in ended:   # a worker pool per group of buildings: close the sessions of its finished threads
                s.close()
        return session

    @property
    def verify(self):
        return self._mine().verify

    def get(self, *args, **kwargs):
        return self._mine().get(*args, **kwargs)

    def request(self, *args, **kwargs):
        return self._mine().request(*args, **kwargs)

    @property
    def session_count(self):
        with self._lock:
            return len(self._all)

    def close(self):
        with self._lock:
            sessions, self._all = self._all, []
        for _thread, session in sessions:
            session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_session(pool_size=None, *, context_factory=None):
    """Session object for a whole batch; every worker thread gets its own session and TLS context.

    ``pool_size`` is kept for the callers' signature: each thread now pools one connection of its own, so the
    number of connections equals the number of workers. ``context_factory`` (zero arguments, returns an
    ``ssl.SSLContext``) replaces the truststore context; the offline test uses it for its control.
    """
    install_log_redaction()
    if os.environ.pop("SSLKEYLOGFILE", None) is not None:
        log.info("SSLKEYLOGFILE removed from the process environment before building the SSL context")
    if context_factory is None:
        context_factory = _default_context_factory()
    return ThreadSessions(context_factory)
