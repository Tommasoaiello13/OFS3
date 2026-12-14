"""Serving the map page must not import the pipeline, torch, cv2 or the model code.

A map server that only serves files was measured at 26 MB fresh and 751 MB after one page load, because ``street_rules()``
imported ``run.street`` (which imports the pipeline and cv2) for three constants. The check runs in a subprocess so that the
imports of other tests of the same session cannot hide a heavy import (or cause one).
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import ofs3

FORBIDDEN = ("torch", "cv2", "ofs3.pipeline", "ofs3.run.street", "ofs3.run.select", "ofs3.segmentation")

CHILD = textwrap.dedent("""
    import http.client, json, sys, threading
    from pathlib import Path
    from ofs3.acquisition import http as acq_http
    from ofs3.live_map import server

    def refuse_key():
        raise ValueError("no key in this test")
    acq_http.require_api_key = refuse_key

    folder = Path(sys.argv[1])
    srv = server.make_server(folder, port=0, use_inputs=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    answers = {}
    for path in ("/", "/events?from=0", "/progress", "/run", "/rules", "/inputs", "/stations",
                 "/frame?case=none&n=0", "/files/cases/c1/orthophoto.png"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        c.request("GET", path, headers={"Host": "127.0.0.1:%d" % port})
        r = c.getresponse()
        body = r.read()
        c.close()
        answers[path] = [r.status, len(body)]
    srv.shutdown()
    srv.server_close()
    heavy = [m for m in FORBIDDEN_NAMES if m in sys.modules]
    print(json.dumps(dict(answers=answers, heavy=heavy)))
""")


def test_serving_the_page_endpoints_imports_no_pipeline_torch_or_cv2(tmp_path):
    events = [dict(kind="settings", seq=1),
              dict(kind="case_start", seq=2, case="c1", point=[48.8, 2.3]),
              dict(kind="query", seq=3, case="c1", pano="PANO_TEST_1"),
              dict(kind="case_end", seq=4, case="c1", payload=dict(orthophoto="cases/c1/orthophoto.png")),
              dict(kind="run_end", seq=5)]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (tmp_path / "cases" / "c1").mkdir(parents=True)
    (tmp_path / "cases" / "c1" / "orthophoto.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    env = dict(os.environ, OFS3_INPUTS=str(tmp_path / "inputs.json"))
    code = "FORBIDDEN_NAMES = %r\n" % (FORBIDDEN,) + CHILD
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=120,
                         env=env, cwd=str(Path(ofs3.__file__).resolve().parent.parent))
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["heavy"] == [], "the page load imported %s" % got["heavy"]
    for path in ("/", "/events?from=0", "/rules", "/run", "/stations"):
        assert got["answers"][path][0] == 200, (path, got["answers"][path])
    assert got["answers"]["/files/cases/c1/orthophoto.png"][0] == 200


def test_the_street_rules_are_the_numbers_the_street_command_uses():
    from ofs3 import config
    from ofs3.live_map import server
    from ofs3.run import select, street
    rules = server.street_rules()
    assert rules["step_m"] == street.STEP_M == config.STREET_STEP_M
    assert rules["snap_m"] == select.SNAP_M == config.STREET_SNAP_M
    assert rules["walk_fallback_m"] == select.WALK_FALLBACK_M == config.STREET_WALK_FALLBACK_M
