"""Text to point: the French address service (Geoplateforme, ``data.geopf.fr/geocodage``), the geocoder of the run.

France only. Another country plugs a function with the same answer dict here; nothing else in the run reads this service.
The answer's ``kind`` (``housenumber``, ``street``, ``locality``, ``municipality``) is how the run tells an address from a
street or a zone: the user does not have to say which one was typed.
"""
SEARCH_URL = "https://data.geopf.fr/geocodage/search"
REVERSE_URL = "https://data.geopf.fr/geocodage/reverse"
TIMEOUT_S = 15


class GeocodeError(RuntimeError):
    """The service answered nothing usable. The message names the query."""


def _first(url, params, session):
    response = session.get(url, params=dict(params, limit=1, index="address"), timeout=TIMEOUT_S)
    if response.status_code != 200:
        raise GeocodeError(f"{params}: HTTP {response.status_code}")
    features = response.json().get("features") or []
    if not features:
        raise GeocodeError(f"{params}: no result")
    lon, lat = features[0]["geometry"]["coordinates"]
    p = features[0]["properties"]
    return dict(lat=float(lat), lon=float(lon), label=p.get("label"), kind=p.get("type"), score=p.get("score"),
                city=p.get("city"))


def search(text, session):
    """``{lat, lon, label, kind, score, city}`` of the best answer for ``text``."""
    return _first(SEARCH_URL, {"q": text}, session)


def reverse(lat, lon, session):
    """The nearest address to a point, same dict."""
    return _first(REVERSE_URL, {"lat": f"{lat:.6f}", "lon": f"{lon:.6f}"}, session)
