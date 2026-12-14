"""Offline TLS test: concurrent workers must never accept an untrusted certificate.

Defect measured on 2026-10-25 (module 1a live TLS probes, truststore 0.10.4, requests 2.34.2, urllib3
2.6.3): one ``requests.Session`` with one ``truststore.SSLContext`` shared by worker threads ACCEPTED expired,
self-signed and untrusted-root certificates and sometimes refused genuine ones. This test reproduces the fail-open
case on loopback, with no internet: a local HTTPS server presents a freshly generated self-signed certificate (on a
machine where an antivirus or proxy re-signs even loopback TLS, the client sees that product's own certificate
instead; either way it is not trusted by the OS store), and every request from many concurrent workers through
``http.make_session`` must be refused.

What it does not show: the control only proves that an explicit per-thread bundle is
honoured; it is not a truststore control. That truststore under threads ACCEPTS a genuine certificate is covered by
the live TLS probes, not by an offline test.

Control: the same server, trusted through an explicit CA bundle (the certificate the server presents, as its own anchor), must
accept every request. truststore reads the OS store and a temporary CA cannot be added to it without touching the
OS store (which this test never does), so the control uses a plain ``ssl`` context built by ``context_factory``,
in the same per-thread factory shape.
"""
import datetime
import ipaddress
import ssl
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from ofs3.acquisition import http

cryptography = pytest.importorskip("cryptography")
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from cryptography.x509.oid import NameOID  # noqa: E402

WORKERS = 8
REQUESTS_PER_WORKER = 16


def _self_signed(directory):
    """Write a fresh self-signed certificate (SAN localhost and 127.0.0.1) and key; return (cert, key) paths."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    return cert_path, key_path


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _TlsServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, tls_context):
        super().__init__(address, _Handler)
        self._tls_context = tls_context

    def finish_request(self, request, client_address):
        try:
            wrapped = self._tls_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return
        try:
            _Handler(wrapped, client_address, self)
        except (ssl.SSLError, OSError):
            pass

    def handle_error(self, request, client_address):
        pass


@pytest.fixture
def tls_server(tmp_path):
    cert, key = _self_signed(tmp_path)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    server = _TlsServer(("127.0.0.1", 0), context)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    # Some machines run a web shield that re-signs even loopback TLS with its own untrusted root (measured here:
    # the certificate served is not the one generated). The control therefore trusts, through an explicit bundle,
    # the certificate the server actually presents, fetched once without verification; for a machine with no
    # interception that is the generated certificate itself. 127.0.0.1 avoids a 2 s IPv6 connect delay.
    anchor = tmp_path / "presented.pem"
    anchor.write_text(ssl.get_server_certificate(("127.0.0.1", port)), encoding="ascii")
    yield f"https://127.0.0.1:{port}/", anchor
    server.shutdown()
    server.server_close()


def _hammer(session, url):
    """WORKERS threads, REQUESTS_PER_WORKER requests each, started together; return the list of outcomes."""
    barrier = threading.Barrier(WORKERS)

    def worker(_):
        barrier.wait()
        out = []
        for _ in range(REQUESTS_PER_WORKER):
            try:
                out.append(f"ACCEPTED {session.get(url, timeout=15).status_code}")
            except requests.exceptions.SSLError:
                out.append("REFUSED")
            except Exception as exc:  # noqa: BLE001 - any other failure is reported, not hidden
                out.append(f"OTHER {type(exc).__name__}")
        return out

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return [o for batch in pool.map(worker, range(WORKERS)) for o in batch]


def test_concurrent_workers_refuse_every_untrusted_certificate(tls_server):
    url, _anchor = tls_server
    session = http.make_session(WORKERS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outcomes = _hammer(session, url)
    assert len(outcomes) == WORKERS * REQUESTS_PER_WORKER
    assert set(outcomes) == {"REFUSED"}, {o: outcomes.count(o) for o in set(outcomes)}
    assert not [w for w in caught if "nverified" in str(w.message)]


def test_control_same_server_accepts_every_request_when_trusted_by_explicit_ca(tls_server):
    url, anchor = tls_server
    session = http.make_session(WORKERS, context_factory=lambda: ssl.create_default_context(cafile=str(anchor)))
    outcomes = _hammer(session, url)
    assert set(outcomes) == {"ACCEPTED 200"}, {o: outcomes.count(o) for o in set(outcomes)}


def test_each_worker_thread_owns_a_session_and_a_context(tls_server):
    url, anchor = tls_server
    contexts = []

    def factory():
        contexts.append(ssl.create_default_context(cafile=str(anchor)))
        return contexts[-1]

    session = http.make_session(WORKERS, context_factory=factory)
    _hammer(session, url)
    assert session.session_count == WORKERS == len(contexts)
    assert len({id(c) for c in contexts}) == WORKERS
    main_session = session._mine()
    assert main_session is session._mine()
    assert session.session_count == 1   # the workers of _hammer have ended: their sessions were closed and dropped
    session.close()
    assert session.session_count == 0
