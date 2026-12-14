"""Model weights: find a local file for a named weight, verified by SHA-256, from an ordered list of sources.

The weights are not part of the source tree (see ``config.WEIGHTS`` for the registry: file name, size, SHA-256 and the
environment variable of each one). ``resolve`` returns the path of a verified local file, trying in this order:

1. ``explicit`` (a path argument), else the registry's environment variable. A path that is given but missing, or whose
   SHA-256 differs, raises: a named file is never silently replaced by another one.
2. The package folder (``package_file``), for a development checkout that carries the file next to the module. A file
   there with another SHA-256 raises. An absent file is not a failure of a source, only an empty lookup location, and
   prints nothing.
3. The cache directory (``OFS3_CACHE_DIR``, else ``$XDG_CACHE_HOME/ofs3``, else ``~/.cache/ofs3``).
4. The Hugging Face Hub, ``<endpoint>/<repo id>/resolve/<revision>/<file>`` (``config.WEIGHTS_HF_*``).
5. A GitHub release asset, ``<release base URL>/<file>`` (``config.WEIGHTS_RELEASE_BASE_URL``).

From source 3 on, every source that cannot be used prints a line starting with ``[FALLBACK ALERT]`` to stderr that names
the source, the reason and the next source tried. A source that is still a placeholder in ``config`` is reported as
"not configured", never skipped silently. A download is written to a temporary file in the cache directory, hashed while
it is written, and renamed into place only if the SHA-256 and the size match, so a partial or wrong download never
becomes a cache entry. With every source exhausted ``WeightsUnavailable`` lists each source and its reason. ``offline=True``
turns the two network sources into reported, unused sources.

A source that serves the file prints ``[weights] <name> from <source>`` to stderr (information, not an alert).
"""
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from . import config

_CHUNK = 1 << 20
_TIMEOUT_S = (10, 60)   # connect, read: per request, not for the whole download


class WeightsUnavailable(ValueError):
    """No source produced the verified weight (every source was tried, none could be used)."""


def sha256_of(path):
    """SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected_sha256, label="file"):
    """Raise ``ValueError`` unless ``path`` has the SHA-256 ``expected_sha256``."""
    got = sha256_of(path)
    if got != expected_sha256:
        raise ValueError("%s %s has sha256 %s, expected %s: not the tested artefact" % (label, path, got, expected_sha256))


def cache_dir():
    """The cache directory: the environment variable ``config.ENV_CACHE_DIR``, else ``ofs3`` under ``XDG_CACHE_HOME``
    when that variable is set, else ``~/.cache/ofs3``."""
    value = os.environ.get(config.ENV_CACHE_DIR, "")
    if value:
        return Path(value)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "ofs3"


def _info(message):
    print("[weights] " + message, file=sys.stderr, flush=True)


def _alert(name, source, reason, next_source):
    print("[FALLBACK ALERT] weights %s: %s not usable (%s), %s" % (
        name, source, reason, ("trying " + next_source) if next_source else "no further source"), file=sys.stderr, flush=True)


def _is_placeholder(value):
    return not value or str(value).startswith("<")


def _allowed_url(url):
    """https anywhere; plain http only to a loopback host (the offline tests)."""
    p = urlparse(url)
    return p.scheme == "https" or (p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost", "::1"))


def _download(url, entry, destination_dir):
    """Download ``url`` to ``destination_dir/<file name>`` through a temporary file; returns the final path. Raises
    ``OSError`` or ``ValueError`` with the reason on any failure; nothing is left under the final name on failure.
    The request goes through ``acquisition.http.make_session``, so TLS is verified against the operating system store
    (truststore) as for every other call of the package, and works where an antivirus or proxy re-signs HTTPS."""
    from .acquisition import http
    if not _allowed_url(url):
        raise ValueError("refusing a non-https URL")
    destination_dir.mkdir(parents=True, exist_ok=True)
    final = destination_dir / entry["filename"]
    fd, tmp_name = tempfile.mkstemp(dir=str(destination_dir), prefix=entry["filename"] + ".", suffix=".part")
    tmp = Path(tmp_name)
    try:
        h = hashlib.sha256()
        size = 0
        with os.fdopen(fd, "wb") as out, http.make_session() as session, \
                session.get(url, stream=True, timeout=_TIMEOUT_S) as r:
            if r.status_code != 200:
                raise OSError("HTTP %d" % r.status_code)
            for chunk in r.iter_content(_CHUNK):
                size += len(chunk)
                if size > entry["size"]:
                    raise ValueError("more than the registered %d bytes" % entry["size"])
                h.update(chunk)
                out.write(chunk)
        if size != entry["size"]:
            raise ValueError("%d bytes, registered %d" % (size, entry["size"]))
        if h.hexdigest() != entry["sha256"]:
            raise ValueError("sha256 %s, registered %s" % (h.hexdigest(), entry["sha256"]))
        os.replace(tmp, final)
        return final
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _from_cache(name, entry, offline):
    path = cache_dir() / entry["filename"]
    if not path.is_file():
        raise OSError("absent in %s" % path.parent)
    got = sha256_of(path)
    if got != entry["sha256"]:
        raise ValueError("%s has sha256 %s, registered %s" % (path, got, entry["sha256"]))
    return path, "cache %s" % path


def _from_hub(name, entry, offline):
    if offline:
        raise OSError("offline")
    if _is_placeholder(config.WEIGHTS_HF_REPO_ID) or _is_placeholder(config.WEIGHTS_HF_REVISION):
        raise OSError("not configured: config.WEIGHTS_HF_REPO_ID / WEIGHTS_HF_REVISION are placeholders")
    url = "%s/%s/resolve/%s/%s" % (config.WEIGHTS_HF_ENDPOINT.rstrip("/"), config.WEIGHTS_HF_REPO_ID,
                                   config.WEIGHTS_HF_REVISION, entry["filename"])
    path = _download(url, entry, cache_dir())
    return path, "Hugging Face Hub %s, downloaded %d bytes, sha256 %s" % (url, entry["size"], entry["sha256"])


def _from_release(name, entry, offline):
    if offline:
        raise OSError("offline")
    if _is_placeholder(config.WEIGHTS_RELEASE_BASE_URL):
        raise OSError("not configured: config.WEIGHTS_RELEASE_BASE_URL is a placeholder")
    url = "%s/%s" % (config.WEIGHTS_RELEASE_BASE_URL.rstrip("/"), entry["filename"])
    path = _download(url, entry, cache_dir())
    return path, "GitHub release %s, downloaded %d bytes, sha256 %s" % (url, entry["size"], entry["sha256"])


_SOURCES = (("cache", _from_cache), ("Hugging Face Hub", _from_hub), ("GitHub release", _from_release))


def resolve(name, explicit=None, offline=False, package_file=None):
    """Local path of the verified weight ``name`` (a key of ``config.WEIGHTS``); see the module docstring for the order.

    ``explicit``: a path that overrides the environment variable. ``package_file``: the package folder location to look
    at first (development checkout). ``offline``: never touch the network."""
    if name not in config.WEIGHTS:
        raise KeyError("unknown weight %r, expected one of %s" % (name, ", ".join(sorted(config.WEIGHTS))))
    entry = config.WEIGHTS[name]
    named = explicit or os.environ.get(entry["env"], "")
    if named:
        if not Path(named).is_file():
            raise FileNotFoundError("weight %s: %s names %s, which is not a file" % (
                name, "the argument" if explicit else entry["env"], named))
        verify(named, entry["sha256"], "weight %s" % name)
        _info("%s from %s" % (name, "the argument" if explicit else entry["env"]))
        return Path(named)
    if package_file and Path(package_file).is_file():
        verify(package_file, entry["sha256"], "weight %s" % name)
        _info("%s from package folder" % name)
        return Path(package_file)
    tried = []
    for i, (source, fn) in enumerate(_SOURCES):
        try:
            path, how = fn(name, entry, offline)
        except Exception as exc:    # every failure of a source is reported and recorded, none is dropped
            reason = str(exc) or type(exc).__name__
            tried.append("%s: %s" % (source, reason))
            _alert(name, source, reason, _SOURCES[i + 1][0] if i + 1 < len(_SOURCES) else None)
            continue
        _info("%s from %s" % (name, how))
        return path
    raise WeightsUnavailable("weight %s (%s, %d bytes) not found; sources tried: %s. Set %s to a local copy or see the "
                             "README section \"Model weights\"." % (name, entry["filename"], entry["size"],
                                                                     "; ".join(tried), entry["env"]))
