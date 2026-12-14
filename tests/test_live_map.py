"""Tests of ``ofs3.live_map.server`` (map page): the reader, the targets, the page words, the replay and the server.

The replay and server tests run on a drawn run folder (``report.synthetic.make_run``) with a small drawn ``decisions.jsonl`` in
each case, in a temporary folder. One optional test replays a real sample run folder when it exists (path in the environment variable
LIVE_MAP_SAMPLE_RUN, no default) and is skipped when the variable is unset or the folder is absent. No browser, no package spawn.
"""
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import unittest
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

from conftest import REAL_SLEEP  # noqa: E402  (conftest turns time.sleep into a no-op)
from ofs3 import config as live_map_config  # noqa: E402
from ofs3.live_map import server as live_map  # noqa: E402
from ofs3.report import synthetic  # noqa: E402

LIVE_DIR = Path(live_map.__file__).resolve().parent
SAMPLE_RUN = Path(os.environ["LIVE_MAP_SAMPLE_RUN"]) if os.environ.get("LIVE_MAP_SAMPLE_RUN") else None
DRIVES = ["C:" + "\\", "C:" + "/", "D:" + "\\", "D:" + "/"]
REFERENCE_PAGE = os.environ.get("LIVE_MAP_REFERENCE_PAGE")
N_DECISIONS = 4


def tmpdir():
    import tempfile
    return tempfile.TemporaryDirectory()


def listing(root):
    return {os.path.join(r, f): (os.stat(os.path.join(r, f)).st_size, os.stat(os.path.join(r, f)).st_mtime_ns)
            for r, _, fs in os.walk(root) for f in fs}


def draw_decisions(case_dir, n=N_DECISIONS):
    """A drawn ``decisions.jsonl`` in the shape of ``run.decisions.note``: step, value, source, score, evidence."""
    steps = [("main", "pano_main", "selection", 0.9), ("plus_t", "pano_next", "selection", 0.8),
             ("class", "A", "frame_class", None), ("registration", {"fit": "plane"}, "registration", 1.5)]
    lines = [json.dumps(dict(step=s, value=v, source=src, score=sc, evidence={"k": i})) for i, (s, v, src, sc) in enumerate(steps[:n])]
    (Path(case_dir) / "decisions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [json.loads(ln) for ln in lines]


def drawn_run(root, n_cases=2):
    run = synthetic.make_run(Path(root) / "run", n_cases=n_cases)
    decisions = {d.name: draw_decisions(d) for d in sorted(p for p in run.iterdir() if p.is_dir())}
    return run, decisions


class Reader(unittest.TestCase):
    def test_half_written_line_is_left_alone(self):
        with tmpdir() as d:
            p = Path(d) / "events.jsonl"
            p.write_bytes(b'{"seq": 1}\n{"seq": 2}\n{"seq": 3, "ke')
            ev, nxt, reset = live_map.read_events(p, 0)
            self.assertEqual([e["seq"] for e in ev], [1, 2])
            self.assertFalse(reset)
            self.assertEqual(nxt, len(b'{"seq": 1}\n{"seq": 2}\n'))
            with open(p, "ab") as fh:
                fh.write(b'y": 1}\n')
            live_map.append_event(p, {"seq": 9})
            ev2, nxt2, _ = live_map.read_events(p, nxt)
            self.assertEqual([e["seq"] for e in ev2], [3, 9])
            self.assertEqual(live_map.read_events(p, nxt2)[0], [])

    def test_non_finite_numbers_reach_the_page_as_null(self):
        with tmpdir() as d:
            p = Path(d) / "events.jsonl"
            live_map.append_event(p, {"seq": 1, "d_m": float("nan"), "far": float("inf")})
            ev, _, _ = live_map.read_events(p, 0)
            self.assertEqual(ev, [{"seq": 1, "d_m": None, "far": None}])
            json.loads(json.dumps(ev, allow_nan=False))

    def test_parallel_appends_keep_whole_lines(self):
        with tmpdir() as d:
            p = Path(d) / "events.jsonl"

            def work(k):
                for i in range(500):
                    live_map.append_event(p, dict(thread=k, i=i))
            threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            live_map.append_event(p, dict(bad=object()))
            ev, _, _ = live_map.read_events(p, 0)
            pairs = {(e["thread"], e["i"]) for e in ev if "thread" in e}
            self.assertEqual(len(p.read_text(encoding="utf-8").splitlines()), len(ev))
            self.assertEqual(len(ev), 4001)
            self.assertEqual(pairs, {(k, i) for k in range(8) for i in range(500)})

    def test_missing_file_and_replaced_file(self):
        with tmpdir() as d:
            p = Path(d) / "events.jsonl"
            self.assertEqual(live_map.read_events(p, 0), ([], 0, False))
            p.write_bytes(b'{"seq": 1}\n')
            ev, nxt, reset = live_map.read_events(p, 500)
            self.assertTrue(reset)
            self.assertEqual(len(ev), 1)

    def test_poll_cost_10000_lines(self):
        with tmpdir() as d:
            p = Path(d) / "events.jsonl"
            with open(p, "w", encoding="utf-8") as fh:
                for i in range(10000):
                    fh.write(json.dumps(dict(kind="decision", case="p2", seq=i, t=i, step="s", value=i, source="x", score=None, evidence={})) + "\n")
            _, end, _ = live_map.read_events(p, 0)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(seq=10000)) + "\n")
            t0 = time.perf_counter()
            for _ in range(100):
                ev, _, _ = live_map.read_events(p, end)
            per_call_ms = (time.perf_counter() - t0) * 10
            print("poll cost, 10000 lines file, 1 new line: %.3f ms per call" % per_call_ms)
            self.assertEqual(len(ev), 1)
            self.assertLess(per_call_ms, 20)


class Targets(unittest.TestCase):
    def test_lines(self):
        ok, bad = live_map.parse_targets("45.4708271,9.2096158\n 12 rue de Rivoli, Paris \n\n91,0\n" + "x" * 201 + '\nsay "hi"\n')
        self.assertEqual(ok, ["45.4708271,9.2096158", "12 rue de Rivoli, Paris"])
        self.assertEqual([b["row"] for b in bad], [3, 4, 5])
        self.assertTrue(all(b["reason"] for b in bad))

    def test_csv_first_column(self):
        ok, bad = live_map.parse_targets('45.47,9.20,note\n"Tour Eiffel, Paris",x\nplace A,2\n', "csv")
        self.assertEqual(ok, ["45.47,9.20", "Tour Eiffel, Paris", "place A"])
        self.assertEqual(bad, [])

    def test_csv_header_names_the_columns_and_is_not_a_target(self):
        ok, bad = live_map.parse_targets("id,Latitude,LON,note\n7,48.85,2.35,a\n8,,2.36,b\n9,48.86,2.37\n", "csv")
        self.assertEqual(ok, ["48.85,2.35", "48.86,2.37"])
        self.assertEqual([(b["row"], b["reason"]) for b in bad], [(2, "latitude or longitude is not a number")])
        ok, bad = live_map.parse_targets('name,address\nA,"12 rue Cler, Paris"\nB,\n', "csv")
        self.assertEqual(ok, ["12 rue Cler, Paris"])
        self.assertEqual([b["reason"] for b in bad], ["empty"])
        ok, _ = live_map.parse_targets("lat,lon\n48.85,2.35\n", "csv")
        self.assertEqual(ok, ["48.85,2.35"])                     # a bare lat,lon header is a header, never an address

    def test_command_has_no_purchase_flag(self):
        cmd = live_map.dry_run_command(["a", "1,2"], "out_dir")
        self.assertEqual(cmd, 'python -m ofs3.run --out "out_dir" -- "a" "1,2"')

    def test_dry_run_command_never_reads_a_target_as_a_flag(self):
        # A target shaped like an option (here the purchase flag) must stay a positional input after "--".
        import argparse
        cmd = live_map.dry_run_command(["--buy", "-33.86,151.21"], "out_dir")
        argv = [a.strip('"') for a in cmd.split()[3:]]
        ap = argparse.ArgumentParser()
        ap.add_argument("inputs", nargs="+")
        ap.add_argument("--out", required=True)
        ap.add_argument("--buy", action="store_true")
        ns = ap.parse_args(argv)
        self.assertFalse(ns.buy)
        self.assertEqual(ns.inputs, ["--buy", "-33.86,151.21"])

    def test_percent_and_exclamation_are_rejected(self):
        for text in ("%PATH%", "a!b!"):
            self.assertIsNone(live_map._target_from_text(text)[0])

    def test_curly_quotes_and_shell_characters_are_rejected(self):
        # PowerShell closes a double quoted string on U+201C, U+201D and U+201E.
        for text in ("x”; calc; “", "x„", "a;b", "a&b", "a|b", "a<b", "a{b}", "a b", "tab\there"):
            self.assertIsNone(live_map._target_from_text(text)[0], repr(text))

    def test_real_addresses_are_accepted(self):
        for text in ("12 rue de Rivoli, Paris", "Place de l’Église, 75004 Paris", "Rue d'Hauteville 12/14",
                     "Straße 5 (Hof), München", "Calle 7 #3-25, Bogotá", "-33.86,151.21", "+48.85,2.35",
                     "東京都渋谷区"):
            self.assertIsNotNone(live_map._target_from_text(text)[0], text)

    def test_the_purchase_is_only_a_text_and_the_one_subprocess_is_the_free_estimate(self):
        # Contract: the page never holds
        # the purchase flag; the server writes it once, inside the text to copy, and starts one process only, the free
        # estimate, whose argument list is built by estimate_argv.
        flag = "--" + "buy"
        self.assertNotIn(flag, (LIVE_DIR / "page.html").read_text(encoding="utf-8"))
        src = (LIVE_DIR / "server.py").read_text(encoding="utf-8")
        # Selection by clicks: the flag is written twice, each time inside a text to copy, the run CLI
        # purchase and the street CLI purchase; the processes started are the free estimates, of estimate_argv and of the
        # selection argv builders (street_argv, area_argv) through _run_cli.
        # Paid run from the map (confirm the payment, then run to the end): the flag is written twice more, in paid_argv, the argument list of a paid run that
        # Launcher starts only on a quote of the server and a confirmation (test_paid_run_...).
        self.assertEqual(src.count(flag), 4)
        self.assertIn(flag, src[src.index("def purchase_command("):src.index("def run_estimate(")])
        self.assertIn(flag, src[src.index("def street_purchase_command("):src.index("def area_argv(")])
        self.assertEqual(src[src.index("def paid_argv("):src.index("class Launcher:")].count(flag), 2)
        # Errors: one subprocess.run, in _cli_text, which both estimates go through so that a timeout is
        # caught in one place; run_estimate passes it estimate_argv, _run_cli the selection argv.
        self.assertEqual(src.count("subprocess.run("), 1)
        self.assertIn("proc = subprocess.run(argv, ", src[src.index("def _cli_text("):src.index("def _shown(")])
        self.assertIn("_cli_text(estimate_argv(", src[src.index("def run_estimate("):src.index("# ----")])
        self.assertIn("_cli_text(argv)", src[src.index("def _run_cli("):src.index("def _cli_text(")])
        for argv in (live_map.street_argv("48.1,2.2", "-48.2,2.3", "left", "out"),
                     live_map.area_argv("Rue de Rivoli, Paris", 200, "out")):
            self.assertNotIn(flag, argv)
            self.assertNotIn("--owned", argv)
            self.assertNotIn("--owned-data", argv)
        # Run button: one child process more, the free run of Launcher.start,
        # `follow` on owned frames; its argument list is the follow command and never carries the purchase flag.
        self.assertEqual(src.count("subprocess.Popen("), 1)
        self.assertIn("subprocess.Popen(cmd, ", src[src.index("    def _spawn(self, cmd, then=None):"):src.index("    def _read(")])
        self.assertNotIn("os.system", src)
        argv = live_map.estimate_argv(["48.85,2.35", "-1,2"], "out")
        self.assertNotIn(flag, argv[:argv.index("--")])
        self.assertNotIn("--owned", argv)
        self.assertEqual(argv[argv.index("--") + 1:], ["48.85,2.35", "-1,2"])

    def test_no_absolute_path_or_path_edit_in_the_folder(self):
        for name in ("server.py", "page.html", "__main__.py", "__init__.py", "README.md"):
            text = (LIVE_DIR / name).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\b[A-Za-z]:[\\/]", text), name)
            for needle in DRIVES:
                self.assertNotIn(needle, text, name)
            self.assertNotIn("sys." + "path", text, name)


class Ports(unittest.TestCase):
    def test_second_server_on_the_same_start_port_moves_on(self):
        with tmpdir() as d:
            first = live_map.make_server(Path(d) / "a", 0)
            try:
                start = first.server_address[1]
                second = live_map.make_server(Path(d) / "b", start, tries=20)
                try:
                    self.assertNotEqual(second.server_address[1], start)
                finally:
                    second.server_close()
            finally:
                first.server_close()


class Words(unittest.TestCase):
    def test_role_and_class_words_are_the_approved_ones(self):
        wm = live_map.web_map
        self.assertEqual(sorted(k for k in wm.GRADE_NAME if k), ["PA", "PB", "PC", "PD"])
        text = live_map.page_text()
        for word in ["main", "next", "previous", "outer next", "outer previous", "seen front on", "front not confirmed",
                     "in perspective or curved", "discarded", "almost all seen", "mostly seen", "partly seen", "largely hidden"]:
            self.assertIn(word, text)
        self.assertNotIn("__CONST__", text)
        self.assertNotIn("__LEAFLET__", text)

    @unittest.skipUnless(REFERENCE_PAGE and Path(REFERENCE_PAGE).is_file(), "LIVE_MAP_REFERENCE_PAGE not set")
    def test_words_match_the_reference_page(self):
        src = Path(REFERENCE_PAGE).read_text(encoding="utf-8")
        role = dict(re.findall(r"(\w+): '([^']+)'", re.search(r"const ROLE = \{(.*?)\};", src).group(1)))
        cls = dict(re.findall(r"(\w+): '([^']+)'", re.search(r"const CLASS = \{(.*?)\};", src).group(1)))
        self.assertEqual(role, live_map.ROLE_WORDS)
        self.assertEqual(cls, live_map.CLASS_WORDS)


class Page(unittest.TestCase):
    """The running panel and the label beside the target point, as far as a text test can see them."""

    def test_running_panel_and_label_beside_the_point(self):
        text = (LIVE_DIR / "page.html").read_text(encoding="utf-8")
        self.assertIn("function running(", text)
        self.assertIn("' steps') + ' so far.", text)   # the running case says its input point and step count in one sentence
        self.assertIn("'<p class=\"lead\">Input point '", text)
        self.assertIn("Newest step", text)
        self.assertIn("direction: 'left'", text)
        self.assertNotIn("direction: 'top'}).addTo(c.group)", text)


PAGE_TEXT = (LIVE_DIR / "page.html").read_text(encoding="utf-8")
PKG_ROOT = LIVE_DIR.parent
NOTE_CALL = re.compile(r"\bnote\(\s*[\w.]+,\s*(?:\"([^\"]+)\"|(\w+))")


def package_note_calls():
    """``[(relative file, line number, step literal or None, step variable or None)]`` of every ``note(`` call outside the tests
    and this folder."""
    out = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT).as_posix()
        if rel.startswith(("tests/", "live_map/")):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = NOTE_CALL.search(line)
            if m and not line.lstrip().startswith("def "):
                out.append((rel, number, m.group(1), m.group(2)))
    return out


def page_table():
    """``{step: [cited "file:line", ...]}`` read from the ``STEPS`` table of the page: the ``// note:`` lines above each key."""
    table, pending, inside = {}, [], False
    for line in PAGE_TEXT.splitlines():
        if line.startswith("const STEPS = {"):
            inside = True
            continue
        if not inside:
            continue
        m = re.match(r"\s*// note: (\S+)$", line)
        if m:
            pending.append(m.group(1))
            continue
        m = re.match(r"\s*'([^']+)':\s*\{stage: (\d)", line)
        if m:
            table[m.group(1)] = (int(m.group(2)), pending)
            pending = []
        elif line.startswith("};"):
            break
    return table


class StepTable(unittest.TestCase):
    """Plain words for the steps: the table of the page against the ``note()`` calls of the package it ships in."""

    def test_calls_were_found(self):
        calls = package_note_calls()
        self.assertGreater(len(calls), 25)   # the released package makes 28 note() calls
        self.assertTrue(all(lit or var in ("role", "near") for _, _, lit, var in calls), [c for c in calls if not (c[2] or c[3] in ("role", "near"))])

    def test_every_step_name_has_an_entry(self):
        table = page_table()
        missing = sorted({lit for _, _, lit, _ in package_note_calls() if lit} - set(table))
        self.assertEqual(missing, [], "a note() step name has no entry in the page table")
        self.assertIn("plus_t", table)
        self.assertIn("minus_t", table)

    def test_every_call_line_is_cited_and_every_citation_is_a_call(self):
        table = page_table()
        cited = {ref for _, refs in table.values() for ref in refs}
        calls = {"%s:%d" % (rel, n) for rel, n, _, _ in package_note_calls()}
        self.assertEqual(sorted(calls - cited), [], "a note() call is not cited by the page")
        for ref in cited:
            rel, number = ref.rsplit(":", 1)
            line = (PKG_ROOT / rel).read_text(encoding="utf-8").splitlines()[int(number) - 1]
            self.assertIsNotNone(NOTE_CALL.search(line), ref)
        for step, (_, refs) in table.items():
            self.assertTrue(refs, step)
            for ref in refs:
                rel, number = ref.rsplit(":", 1)
                line = (PKG_ROOT / rel).read_text(encoding="utf-8").splitlines()[int(number) - 1]
                m = NOTE_CALL.search(line)
                self.assertTrue(m.group(1) == step or (m.group(2) in ("role", "near") and step in ("plus_t", "minus_t")), (step, ref, line))

    def test_stage_lines_are_clock_steps(self):
        refs = re.findall(r"// stage: (\S+)", PAGE_TEXT)
        self.assertGreaterEqual(len(refs), 7)
        for ref in refs:
            rel, number = ref.rsplit(":", 1)
            self.assertIn("clock.step(", (PKG_ROOT / rel).read_text(encoding="utf-8").splitlines()[int(number) - 1], ref)
        grade = re.search(r"// grade: (\S+)", PAGE_TEXT).group(1)
        rel, number = grade.rsplit(":", 1)
        self.assertIn("def case_payload", (PKG_ROOT / rel).read_text(encoding="utf-8").splitlines()[int(number) - 1])

    def test_stage_bar_has_the_six_stages_and_every_step_a_stage(self):
        for label in ("Find the street", "Choose stations", "Check the views", "Look for the top", "Compose", "Grade"):
            self.assertIn("label: '%s'" % label, PAGE_TEXT)
        for step, (stage, _) in page_table().items():
            self.assertIn(stage, range(0, 6), step)
        self.assertEqual(page_table()["stop"][0], 0)

    def test_first_line_holds_no_raw_value(self):
        self.assertIn("details", PAGE_TEXT)
        self.assertIn("<summary>Details</summary>", PAGE_TEXT)


@unittest.skipUnless(shutil.which("node"), "node not on the path")
class PureState(unittest.TestCase):
    """``state(events, upto)`` from the page, run in node: same answer for the same input, folded repeats, stage lights."""

    @classmethod
    def setUpClass(cls):
        block = PAGE_TEXT.split("// BEGIN pure")[1].split("// END pure")[0]
        cls.tmp = tmpdir()
        script = Path(cls.tmp.name) / "run_state.js"
        script.write_text("const C = {role: {main: 'main', plus_t: 'next', minus_t: 'previous'}};\n" + block + "\n"
                          "const ev = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));\n"
                          "const out = {};\n"
                          "out.a = state(ev, ev.length); out.b = state(ev, ev.length); out.zero = state(ev, 0);\n"
                          "out.prefix = ev.map((_, k) => JSON.stringify(state(ev, k)) === JSON.stringify(state(ev.slice(0, k), k)));\n"
                          "out.texts = ev.filter(e => e.kind === 'decision').map(e => plain(e));\n"
                          "out.mid = state(ev, 2);\n"
                          "console.log(JSON.stringify(out));\n", encoding="utf-8")
        events = [
            dict(kind="case_start", case="A1", point=[1.0, 2.0], t=0.1),
            dict(kind="decision", case="A1", t=0.2, step="main station", value="mQxLDfTKE9iEW_MMda5dfQ", source="nearest", score=1.5, evidence={}),
            dict(kind="decision", case="A1", t=0.3, step="keep view", value=False, source="view_class", score=0.07, evidence={"role": "plus_t"}),
            dict(kind="decision", case="A1", t=0.4, step="keep view", value=False, source="view_class", score=0.07, evidence={"role": "plus_t"}),
            dict(kind="decision", case="A1", t=0.5, step="truncation", value="COMPLETE", source="truncation", score=None, evidence={"role": "main", "pitch": 0.0}),
            dict(kind="decision", case="A1", t=0.6, step="code", value="c98fd66a4a2e", source="sha", score=None, evidence={}),
            dict(kind="decision", case="A1", t=0.7, step="a step nobody wrote", value=[1, 2], source="x", score=None, evidence={}),
            dict(kind="decision", case="A1", t=0.71, step="principal side", value="needs a station beyond", source="main frame asked the side, separator silent at the side frame", score=None, evidence={"role": "plus_t"}),
            dict(kind="decision", case="A1", t=0.72, step="principal side", value="needs a station beyond", source="instance at the column of the main axis", score=None, evidence={"role": "plus_t"}),
            dict(kind="decision", case="A1", t=0.73, step="grid", value=17, source="foot", score=None, evidence={"owned": 9, "shared": 4}),
            dict(kind="decision", case="A1", t=0.74, step="grid", value=17, source="foot", score=None, evidence={}),
            dict(kind="case_end", case="A1", t=0.8, payload=dict(grade="PB", grade_name="mostly seen", stations=[])),
            dict(kind="run_end", t=0.9),
        ]
        events_file = Path(cls.tmp.name) / "events.json"
        events_file.write_text(json.dumps(events), encoding="utf-8")
        done = subprocess.run(["node", str(script), str(events_file)], capture_output=True, text=True, timeout=60)
        if done.returncode:
            raise AssertionError(done.stderr)
        cls.out = json.loads(done.stdout)
        cls.events = events

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_input_same_state(self):
        self.assertEqual(self.out["a"], self.out["b"])
        self.assertEqual(self.out["zero"]["rows"], [])
        self.assertIsNone(self.out["zero"]["active"])

    def test_state_at_k_does_not_depend_on_later_events(self):
        self.assertTrue(all(self.out["prefix"]))

    def test_identical_consecutive_steps_fold(self):
        rows = self.out["a"]["rows"]
        keep = [r for r in rows if r.get("ev") and r["ev"]["step"] == "keep view"]
        self.assertEqual(len(keep), 1)
        self.assertEqual(keep[0]["count"], 2)

    def test_stages_light_on_first_event_and_grade_at_the_end(self):
        mid = self.out["mid"]["cases"]["A1"]
        self.assertTrue(mid["stages"][2])
        self.assertFalse(mid["stages"][3])
        self.assertEqual(mid["cur"], 2)
        end = self.out["a"]["cases"]["A1"]
        self.assertTrue(end["stages"][3] and end["stages"][4] and end["stages"][5] and end["stages"][6])
        self.assertEqual(end["cur"], 0)
        self.assertTrue(self.out["a"]["ended"])

    def test_first_line_has_no_hash_and_unknown_step_is_raw(self):
        texts = self.out["texts"]
        for t in texts[:5]:
            self.assertNotIn("mQxLDfTKE9iEW_MMda5dfQ", t["text"])
            self.assertNotIn("c98fd66a4a2e", t["text"])
            self.assertTrue(t["known"])
        self.assertFalse(texts[5]["known"])
        self.assertIn("a step nobody wrote", texts[5]["text"])

    def test_two_decisions_with_different_sources_never_read_the_same(self):
        texts = self.out["texts"]
        self.assertNotEqual(texts[6]["text"], texts[7]["text"])
        self.assertNotEqual(texts[8]["text"], texts[9]["text"])


class Interaction(unittest.TestCase):
    """The scrubber, the linking, the filter, the keys and the motion rules, as far as the page text shows them."""

    def test_scrubber_and_one_path(self):
        for part in ('id="slider"', 'type="range"', 'id="play"', 'id="golive"', 'id="speed"', "const SPEEDS = [1, 2, 4]", "function go(", "function togglePlay("):
            self.assertIn(part, PAGE_TEXT)
        self.assertEqual(PAGE_TEXT.count("paint(state("), 1, "the state is built in one place only")

    def test_linking_and_filter(self):
        for part in ("function hl(", "function pickStation(", "'mouseover'", "'mouseout'", "function focusOn(", "data-stage", "aria-pressed", 'id="flt"', "function follow("):
            self.assertIn(part, PAGE_TEXT)

    def test_bottom_sheet_pad_single_scroll_and_plain_words(self):
        self.assertIn("@media (max-width: 999px)", PAGE_TEXT)
        self.assertIn("height: 45vh", PAGE_TEXT)
        self.assertIn("function pad()", PAGE_TEXT)
        self.assertIn("Math.round(window.innerHeight * 0.45)", PAGE_TEXT)
        scrolling = set(re.findall(r"(#[\w-]+)\s*\{[^}]*overflow-y: auto", PAGE_TEXT))
        self.assertEqual(scrolling, {"#side", "#input"}, "the panel and the targets card are the only scrolling boxes")
        self.assertIn("'Finished: '", PAGE_TEXT)
        self.assertIn("of the image not trusted", PAGE_TEXT)
        self.assertNotIn("'untrusted'", PAGE_TEXT)
        self.assertIn("target point", PAGE_TEXT)
        self.assertIn("st.order.length > 1", PAGE_TEXT)
        ref = re.search(r"// measure: (\S+)", PAGE_TEXT).group(1)
        rel, number = ref.rsplit(":", 1)
        self.assertIn("u = R0 + R3", (PKG_ROOT / rel).read_text(encoding="utf-8").splitlines()[int(number) - 1])

    def test_keys(self):
        for part in ("'keydown'", "'Escape'", "'ArrowLeft'", "'ArrowRight'", "togglePlay()"):
            self.assertIn(part, PAGE_TEXT)

    def test_motion_is_state_only_and_reduced_motion_is_respected(self):
        self.assertIn("prefers-reduced-motion: reduce", PAGE_TEXT)
        self.assertIn("animation: none !important", PAGE_TEXT)
        self.assertIn("transition: none !important", PAGE_TEXT)
        self.assertIn("matchMedia('(prefers-reduced-motion: reduce)')", PAGE_TEXT)
        self.assertIn("flyTo(c, z, {duration: 0.4})", PAGE_TEXT)
        self.assertIn("animation: fadein 200ms", PAGE_TEXT)
        for banned in ("backdrop-filter", "gradient", "text-shadow"):
            self.assertNotIn(banned, PAGE_TEXT)
        for px in re.findall(r"border-radius:\s*(\d+)px", PAGE_TEXT):
            self.assertLessEqual(int(px), 12)
        self.assertIsNone(re.search(r"border-(left|right):\s*[2-9]px", PAGE_TEXT), "side stripe border")

    def test_type_scale_fonts_and_tokens(self):
        for part in ("--t0: 12px; --t1: 14px; --t2: 17px; --t3: 22px; --t4: 28px", "IBM Plex Sans", "IBM Plex Mono", ":root {", "oklch("):
            self.assertIn(part, PAGE_TEXT)
        # The base style uses the type scale only; the published palette (the thesis figures' style) sets its own sizes,
        # none below the 12 px of the smallest step of the scale.
        base, published = PAGE_TEXT.split("/* Published palette", 1)
        self.assertEqual(sorted(set(re.findall(r"font-size:\s*(\d+)px", base))), [])
        self.assertTrue(all(int(px) >= 12 for px in re.findall(r"font-size:\s*(\d+)px", published)))

    def test_contrast_of_the_text_tokens_is_aa(self):
        def rgb(spec):
            l, c, h = re.match(r"oklch\(([\d.]+)%\s+([\d.]+)\s+([\d.]+)\)", spec).groups()
            l, c, h = float(l) / 100, float(c), math.radians(float(h))
            a, b = c * math.cos(h), c * math.sin(h)
            l_, m_, s_ = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3, (l - 0.1055613458 * a - 0.0638541728 * b) ** 3, (l - 0.0894841775 * a - 1.2914855480 * b) ** 3
            lin = (4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_, -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                   -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)
            r, g, bl = (min(1.0, max(0.0, x)) for x in lin)
            return 0.2126 * r + 0.7152 * g + 0.0722 * bl

        tok = dict(re.findall(r"--([\w-]+):\s*(oklch\([^)]*\))\s*[;]", PAGE_TEXT.split("</style>")[0]))
        white = "oklch(100% 0 0)"

        def ratio(a, b):
            hi, lo = sorted((rgb(a), rgb(b)), reverse=True)
            return (hi + 0.05) / (lo + 0.05)
        pairs = [("ink", "bg"), ("ink", "card"), ("mute", "bg"), ("mute", "card"), ("mute", "soft"), ("accent", "card"), ("ink", "accent-soft"),
                 ("warn", "card"), ("accent", "bg")]
        for a, b in pairs:
            self.assertGreaterEqual(ratio(tok[a], tok[b]), 4.5, (a, b))
        self.assertGreaterEqual(ratio(white, tok["accent"]), 4.5)
        self.assertGreaterEqual(ratio(white, tok["ink"]), 4.5)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tmpdir()
        cls.run_dir, cls.decisions = drawn_run(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "replay"
        cls.before = listing(cls.run_dir)
        cls.n = live_map.replay(cls.run_dir, cls.out, speed=0)
        cls.after = listing(cls.run_dir)
        raw = (cls.out / "events.jsonl").read_text(encoding="utf-8")
        cls.events = [json.loads(ln, parse_constant=cls._no_nan) for ln in raw.splitlines()]

    @staticmethod
    def _no_nan(name):
        raise AssertionError("non finite number " + name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_folder_untouched(self):
        self.assertEqual(self.before, self.after)

    def test_event_count_and_kinds(self):
        total = sum(len(v) for v in self.decisions.values()) + 2 * 2 + 1
        self.assertEqual(self.n, total)
        self.assertEqual(len(self.events), total)
        kinds = []
        for name in sorted(self.decisions):
            kinds += ["case_start"] + ["decision"] * len(self.decisions[name]) + ["case_end"]
        self.assertEqual([e["kind"] for e in self.events], kinds + ["run_end"])
        self.assertEqual([e["seq"] for e in self.events], list(range(1, self.n + 1)))
        ts = [e["t"] for e in self.events]
        self.assertEqual(ts, sorted(ts))

    def test_decisions_unchanged_but_three_keys(self):
        for name, want_list in self.decisions.items():
            got = [e for e in self.events if e["kind"] == "decision" and e["case"] == name]
            self.assertEqual(len(got), len(want_list))
            for want, ev in zip(want_list, got):
                rest = {k: v for k, v in ev.items() if k not in ("case", "seq", "t", "kind")}
                self.assertEqual(rest, want)

    def test_case_end_payload(self):
        ends = [e for e in self.events if e["kind"] == "case_end"]
        self.assertEqual([e["case"] for e in ends], ["S1", "S2"])
        for e in ends:
            p = e["payload"]
            self.assertEqual(p["grade"], "PB")
            self.assertEqual(p["orthophoto"], "cases/%s/orthophoto.png" % e["case"])
            self.assertTrue((self.out / p["orthophoto"]).is_file())
        self.assertEqual(len(ends[0]["payload"]["stations"]), 3)
        self.assertEqual(len(ends[1]["payload"]["stations"]), 4)
        start = self.events[0]
        self.assertEqual(start["kind"], "case_start")
        self.assertEqual(len(start["point"]), 2)

    def test_progress_written(self):
        p = json.loads((self.out / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual((p["done"], p["total"]), (2, 2))

    def test_replay_refuses_a_used_folder(self):
        with self.assertRaises(SystemExit):
            live_map.replay(self.run_dir, self.out, speed=0)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tmpdir()
        cls.run_dir, cls.decisions = drawn_run(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "srv"
        cls.n = live_map.replay(cls.run_dir, cls.out, speed=0)
        t0 = time.perf_counter()
        cls.server = live_map.make_server(cls.out, 0)
        print("make_server: %.3f s" % (time.perf_counter() - t0))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def get(self, path, method="GET", body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, body=body)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def test_bound_to_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page_and_events(self):
        st, data = self.get("/")
        self.assertEqual(st, 200)
        self.assertIn(b"Live map", data)
        st, data = self.get("/events?from=0")
        d = json.loads(data)
        self.assertEqual(len(d["events"]), self.n)
        st, data = self.get("/events?from=%d" % d["next"])
        self.assertEqual(json.loads(data)["events"], [])

    def test_files_and_path_escape(self):
        st, data = self.get("/files/cases/S1/orthophoto.png")
        self.assertEqual(st, 200)
        self.assertTrue(data.startswith(b"\x89PNG"))
        for bad in ["/files/../x", "/files/%2e%2e/%2e%2e/secret", "/files/..%5c..%5cx", "/files//etc/passwd", "/files/" + "C:" + "/Windows/win.ini",
                    "/files/cases/../../x", "/files/cases/S1/"]:
            self.assertEqual(self.get(bad)[0], 404, bad)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest("GET", "/files/../../../../Windows/win.ini", skip_host=False)
        c.endheaders()
        self.assertEqual(c.getresponse().status, 404)

    def test_post_targets(self):
        st, data = self.get("/targets?mode=lines", "POST", b"45.47,9.20\nbad line \"q\"\n")
        d = json.loads(data)
        self.assertEqual(st, 200)
        self.assertEqual(d["accepted"], ["45.47,9.20"])
        self.assertEqual(len(d["rejected"]), 1)
        self.assertIn("45.47,9.20", (self.out / "targets.csv").read_text(encoding="utf-8"))
        self.assertNotIn("--" + "buy", d["command"])
        st, data = self.get("/progress")
        self.assertEqual(json.loads(data)["total"], 2)

    def raw(self, method, path, headers, body=None):
        """A request with the Host and other headers given verbatim (``http.client`` would add its own Host)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in headers.items():
            c.putheader(k, v)
        if body is not None:
            c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    def test_foreign_host_and_origin_refused(self):
        """A DNS rebinding page sends its own name as Host, a cross site page sends
        its Origin; both get 403 and the run folder is not written. The server's own names still get 200."""
        own, local = "127.0.0.1:%d" % self.port, "localhost:%d" % self.port
        for path in ("/", "/events?from=0", "/files/cases/S1/orthophoto.png"):
            self.assertEqual(self.raw("GET", path, {"Host": "attacker.example:%d" % self.port}), 403, path)
        self.assertEqual(self.raw("GET", "/", {}), 403)
        self.assertEqual(self.raw("GET", "/", {"Host": local}), 200)
        named = "ofs3.localhost:%d" % self.port      # the name the page is opened at (RFC 6761 loopback name)
        self.assertEqual(self.raw("GET", "/", {"Host": named, "Origin": "http://" + named}), 200)
        self.assertEqual(self.raw("GET", "/", {"Host": "evil.localhost:%d" % self.port}), 403)
        self.assertEqual(self.raw("GET", "/", {"Host": own, "Origin": "http://" + own}), 200)
        csv = self.out / "targets.csv"
        before = csv.read_bytes() if csv.is_file() else None
        body = b"1.0,2.0\n"
        for origin in ("http://attacker.example", "null", "https://" + own):
            self.assertEqual(self.raw("POST", "/targets?mode=lines", {"Host": own, "Origin": origin}, body), 403, origin)
        self.assertEqual(csv.read_bytes() if csv.is_file() else None, before)
        self.assertEqual(self.raw("POST", "/targets?mode=lines", {"Host": own, "Origin": "http://" + own}, body), 200)
        for site, code in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
            self.assertEqual(self.raw("GET", "/", {"Host": own, "Sec-Fetch-Site": site}), code, site)
        self.assertEqual(self.raw("POST", "/targets?mode=lines", {"Host": "attacker.example", "Content-Length": "x"}), 403)

    def test_server_does_not_write_events(self):
        before = (self.out / "events.jsonl").stat().st_mtime_ns
        self.get("/events?from=0")
        self.assertEqual(before, (self.out / "events.jsonl").stat().st_mtime_ns)


@unittest.skipUnless(SAMPLE_RUN and (SAMPLE_RUN / "p2" / "run_record.json").is_file(), "LIVE_MAP_SAMPLE_RUN not set or folder absent")
class SampleP2(unittest.TestCase):
    """Optional check on a real sample run folder (read only): grade PB, four stations, the decisions unchanged."""

    def test_p2_replay(self):
        case = SAMPLE_RUN / "p2"
        before = listing(SAMPLE_RUN)
        with tmpdir() as d:
            out = Path(d) / "replay"
            n = live_map.replay(SAMPLE_RUN, out, speed=0)
            events = [json.loads(ln) for ln in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            decisions = [json.loads(ln) for ln in (case / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(n, len(decisions) + 3)
            end = [e for e in events if e["kind"] == "case_end"][0]["payload"]
            self.assertEqual(end["grade"], "PB")
            self.assertEqual(len(end["stations"]), 4)
            got = [e for e in events if e["kind"] == "decision"]
            for want, ev in zip(decisions, got):
                self.assertEqual({k: v for k, v in ev.items() if k not in ("case", "seq", "t", "kind")}, want)
        self.assertEqual(before, listing(SAMPLE_RUN))


def test_show_writes_the_map_next_to_the_run_never_inside_it(tmp_path):
    from ofs3.live_map import server
    run = tmp_path / "OUT"
    assert server.default_map_dir(run) == (tmp_path / "OUT_map").resolve()
    assert server.default_map_dir(str(run) + "/") == (tmp_path / "OUT_map").resolve()


def test_record_heading_reads_the_run_record_with_an_alert_and_never_invents(capsys):
    """A v3 run folder has no world frame: the map takes the composed heading, else the input heading, each with an
    alert; with neither it stays None (no direction is drawn)."""
    from ofs3.live_map import server
    assert server.record_heading({"composition": {"heading_deg": 110.97}, "inputs": {"heading": 5}}, "S18") == 110.97
    assert "composition.heading_deg" in capsys.readouterr().out
    assert server.record_heading({"inputs": {"heading": 42}}, "N01") == 42.0
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert server.record_heading({"composition": {"heading_deg": None}, "inputs": {}}, "N02") is None
    assert capsys.readouterr().out == ""


def test_station_ids_keep_the_last_choice_of_each_role_and_no_position():
    """The map stores pano ids only (Service Specific Terms, acquisition/metadata.py Memo); a later note of a role wins."""
    events = [dict(kind="decision", case="A", step="main station", value="p1"),
              dict(kind="decision", case="A", step="plus_t", value="p2"),
              dict(kind="decision", case="A", step="main station", value="p3"),
              dict(kind="decision", case="A", step="walk query", value=None),
              dict(kind="case_end", case="A", payload={})]
    assert live_map.station_ids(events) == {"A": {"main": "p3", "plus_t": "p2"}}


def test_station_ids_draw_the_outer_stations_the_chain_read():
    """An outer station of the chain is named by the ``outer`` of the previous station's "principal side" note and is
    drawn only when the run read it (a later note with its own role); the last outer of a chain, never read, is not."""
    def side(role, outer):
        return dict(kind="decision", case="A", step="principal side", value="needs a station beyond",
                    evidence=dict(side="plus", role=role, outer=outer))
    events = [dict(kind="decision", case="A", step="main station", value="p1"),
              dict(kind="decision", case="A", step="plus_t", value="p2"),
              side("plus_t", "o1"), side("out_plus", "o2"), side("out2_plus", "o3")]
    assert live_map.station_ids(events) == {"A": {"main": "p1", "plus_t": "p2", "out_plus": "o1", "out2_plus": "o2"}}


def test_station_positions_without_a_key_alert_once_and_draw_nothing(monkeypatch, capsys):
    from ofs3.acquisition import http as gsv_http

    def no_key(*a, **k):
        raise ValueError("no API key")
    monkeypatch.setattr(gsv_http, "require_api_key", no_key)
    positions = live_map.StationPositions()
    events = [dict(kind="decision", case="A", step="main station", value="p1")]
    for _ in range(2):
        got = positions.resolve(events)
        assert got["ok"] is False and got["cases"] == {} and got["reason"]
    assert capsys.readouterr().out.count("[FALLBACK ALERT]") == 1


def test_station_positions_take_only_ok_answers(monkeypatch):
    from ofs3.acquisition import http as gsv_http, metadata
    monkeypatch.setattr(gsv_http, "require_api_key", lambda *a, **k: "k")
    monkeypatch.setattr(gsv_http, "make_session", lambda: None)
    answers = {"p1": dict(status="OK", lat=48.1, lon=2.3), "p2": dict(status="ZERO_RESULTS", lat=None, lon=None)}
    monkeypatch.setattr(metadata, "by_pano_many", lambda ids, s, api_key=None, memo=None: {i: answers[i] for i in ids})
    events = [dict(kind="decision", case="A", step="main station", value="p1"),
              dict(kind="decision", case="A", step="minus_t", value="p2")]
    got = live_map.StationPositions().resolve(events)["cases"]["A"]
    assert got["main"] == {"lat": 48.1, "lon": 2.3}
    assert got["minus_t"]["lat"] is None and got["minus_t"]["status"] == "ZERO_RESULTS"


def test_write_layers_cut_to_the_orthophoto_and_list_them(tmp_path):
    import numpy as np
    from PIL import Image
    case = tmp_path / "C1"
    case.mkdir()
    H, W, r0, r1 = 10, 8, 2, 8
    Image.new("RGB", (W, r1 - r0)).save(case / "orthophoto.png")
    owner = np.full((H, W), -1, np.int8)
    owner[:, :4], owner[:, 4:] = 0, 1
    cmap = np.ones((H, W), np.int8)
    np.savez(case / "product.npz", owner=owner, building=np.ones((H, W), bool), masked=np.zeros((H, W), bool),
             class_map_image=cmap[r0:r1], crop_rows=np.array([r0, r1]), crop_cols=np.array([0, W]))
    (case / "run_record.json").write_text(json.dumps({"stations": ["main", "minus_t"]}), encoding="utf-8")
    dst = tmp_path / "map" / "C1"
    layers = live_map.write_layers(case, dst)
    assert [l["id"] for l in layers] == ["classes", "owner", "building", "masked"]
    for l in layers:
        with Image.open(dst / l["file"]) as im:
            assert im.size == (W, r1 - r0) and im.mode == "RGBA"
    owner_legend = next(l for l in layers if l["id"] == "owner")["legend"]
    assert [t for _, t in owner_legend] == ["main", "previous"]
    assert json.loads((dst / "layers.json").read_text(encoding="utf-8"))["layers"] == layers


# ---- follow: the observer of a run -------------------------------------------------------------------
def _observed_attributes():
    from ofs3 import pipeline
    from ofs3.orthophoto import owner, warp
    from ofs3.run import batch, decisions, frames, select, street, walk
    return [(batch, "run_owned"), (select, "choose"), (batch, "note"), (select, "note"), (walk, "note"),
            (street, "note"), (batch, "owned_tiles_group"), (frames.Reader, "read"), (pipeline, "compose_case"),
            (warp, "stage"), (owner, "compose_drawn"), (decisions, "write")]


def test_observer_restores_every_attribute_it_wraps(tmp_path):
    from ofs3.live_map import observe
    before = [getattr(o, n) for o, n in _observed_attributes()]
    with observe.Observer(tmp_path):
        during = [getattr(o, n) for o, n in _observed_attributes()]
    after = [getattr(o, n) for o, n in _observed_attributes()]
    assert all(a is not b for a, b in zip(before, during))
    assert all(a is b for a, b in zip(before, after))
    assert [e["kind"] for e in live_map.all_events(tmp_path)] == ["settings", "run_end"]


def test_observer_streams_queries_pool_and_decisions_and_returns_the_originals_results(tmp_path, monkeypatch):
    """A fake run through the wrapped attributes: every call reaches the original with the same arguments and returns
    its result unchanged; the map gets case_start, query, pool and live decision events, and the pano position stays in
    memory, never in the events file."""
    from types import SimpleNamespace
    from ofs3.live_map import observe
    from ofs3.run import batch, select
    from ofs3.run.decisions import note as real_note
    seen = {}

    def fake_choose(lookup, target, log, owned=()):
        seen["answer"] = lookup(target[0], target[1], 4.0)
        batch.note(log, "main station", "pano1", "fake")
        return SimpleNamespace(status="OK", pool=[dict(pano_id="pano1", s_m=0.0, d_m=12.0, lat=1.0, lon=2.0)],
                               stations={"main": dict(pano_id="pano1")})

    def fake_run_owned(targets, lookup, *a, **k):
        for t in targets:
            t.choice = select.choose(lookup, t.point, t.log)
        return "table"

    monkeypatch.setattr(select, "choose", fake_choose)
    monkeypatch.setattr(batch, "run_owned", fake_run_owned)
    monkeypatch.setattr(batch, "note", real_note)
    answer = dict(status="OK", pano_id="pano1", lat=48.5, lon=2.5)
    t = batch.Target("C1", (48.0, 2.0))
    with observe.Observer(tmp_path):
        assert batch.run_owned([t], lambda la, lo, r: dict(answer)) == "table"
    assert seen["answer"] == answer and t.choice.status == "OK" and t.log[-1]["step"] == "main station"
    events = live_map.all_events(tmp_path)
    assert [e["kind"] for e in events] == ["settings", "case_start", "query", "decision", "pool", "run_end"]
    events = events[1:]
    q = events[1]
    assert q["case"] == "C1" and q["at"] == [48.0, 2.0] and q["pano"] == "pano1" and q["status"] == "OK"
    assert events[3]["chosen"] == {"main": "pano1"} and events[3]["candidates"][0]["pano"] == "pano1"
    assert observe.KNOWN_POSITIONS["pano1"] == (48.5, 2.5)
    text = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert "48.5" not in text      # the answered position is not written


def test_mask_picture_uses_the_cityscapes_colours_and_outlines_the_target():
    import numpy as np
    from ofs3.live_map import observe
    labels = np.full((20, 20), 2, np.int16)
    labels[:5] = 10
    central = np.zeros((20, 20), bool)
    central[8:16, 8:16] = True
    pic = observe.mask_picture(labels, central)
    assert tuple(pic[0, 0]) == (180, 130, 70)          # sky, Cityscapes (70, 130, 180) as BGR
    assert tuple(pic[18, 2]) == (70, 70, 70)           # building
    assert tuple(pic[8, 12]) == observe.TARGET_EDGE_BGR


def test_follow_refuses_a_purchase_and_a_run_without_owned_frames(tmp_path, capsys):
    from ofs3.live_map import observe
    flag = "--" + "buy"
    assert observe.follow(tmp_path / "a", [flag, "--cap-frames", "9", "--out", "o", "--", "1,2"], serve=False) == 2
    assert observe.follow(tmp_path / "b", ["--out", "o", "--", "1,2"], serve=False) == 2
    assert not (tmp_path / "a" / "events.jsonl").exists() and not (tmp_path / "b" / "events.jsonl").exists()
    # A street side composes owned frames with --owned-data (run/street.py): it must not be taken for --owned, and a
    # street side without it is refused like any other run.
    assert observe.follow(tmp_path / "c", ["street", "--from=1,2", "--to=1,3", "--side", "left", "--out", "o"], serve=False) == 2
    assert observe.follow(tmp_path / "d", ["street", "--owned-data", "D", flag, "--out", "o"], serve=False) == 2
    assert observe.follow(tmp_path / "e", ["--owned-data", "D", "--out", "o", "--", "1,2"], serve=False) == 2


def test_frame_route_serves_only_a_frame_named_by_an_event(tmp_path):
    jpg = tmp_path / "frame.jpg"
    jpg.write_bytes(b"\xff\xd8\xff")
    other = tmp_path / "secret.txt"
    other.write_text("x", encoding="utf-8")
    events = [dict(kind="frame", case="C1", n=1, path=str(jpg)), dict(kind="frame", case="C1", n=2, path=str(other))]
    assert live_map.frame_path(events, "C1", 1) == jpg
    assert live_map.frame_path(events, "C1", 2) is None        # not an image
    assert live_map.frame_path(events, "C1", 3) is None        # named by no event
    assert live_map.frame_path(events, "C2", 1) is None


def test_estimate_reads_the_budget_line_and_offers_the_purchase_as_text(monkeypatch, tmp_path):
    line = ("1 addresses, 0 street sides: 0 survey frames, 0.0 USD to find the buildings; then 12 to 15 frames for each "
            "building found; addresses alone 12 to 15 frames, 0.084 to 0.105 USD")
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=line + "\nnothing bought\n", stderr="")
    monkeypatch.setattr(live_map.subprocess, "run", fake_run)
    got = live_map.run_estimate(["48.85,2.35"], tmp_path)
    assert got["ok"] and got["numbers"]["hi"] == 15 and got["numbers"]["usd_hi"] == 0.105
    assert "--cap-frames 15" in got["purchase"] and got["purchase"].endswith('"48.85,2.35"')
    assert len(calls) == 1 and ("--" + "buy") not in calls[0]


def test_stations_answer_also_places_the_searched_panos(monkeypatch):
    from ofs3.acquisition import http as gsv_http, metadata
    monkeypatch.setattr(gsv_http, "require_api_key", lambda *a, **k: "k")
    monkeypatch.setattr(gsv_http, "make_session", lambda: None)
    answers = {"p1": dict(status="OK", lat=48.1, lon=2.3), "w1": dict(status="OK", lat=48.2, lon=2.4)}
    monkeypatch.setattr(metadata, "by_pano_many", lambda ids, s, api_key=None, memo=None: {i: answers[i] for i in ids})
    events = [dict(kind="decision", case="A", step="main station", value="p1"),
              dict(kind="decision", case="A", step="walk query", value="w1")]
    got = live_map.StationPositions().resolve(events)
    assert got["panos"] == {"p1": {"lat": 48.1, "lon": 2.3}, "w1": {"lat": 48.2, "lon": 2.4}}


@unittest.skipUnless(shutil.which("node"), "node not on the path")
def test_page_state_files_the_follow_events_per_case_and_lights_their_stages(tmp_path):
    """The page's pure ``state`` with the kinds follow writes: each lands in its case field, lights its stage, and only
    pool, stations and merge leave a line in the timeline; the view decisions are kept per case for the film."""
    block = PAGE_TEXT.split("// BEGIN pure")[1].split("// END pure")[0]
    script = tmp_path / "s.js"
    script.write_text("const C = {role: {main: 'main', plus_t: 'next', minus_t: 'previous'}};\n" + block +
                      "\nconst ev = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));\n"
                      "console.log(JSON.stringify(state(ev, ev.length)));\n", encoding="utf-8")
    events = [dict(kind="case_start", case="A", point=[1.0, 2.0], t=0.0),
              dict(kind="query", case="A", at=[1.0, 2.0], radius_m=10, status="OK", pano="p1", t=0.1),
              dict(kind="query", case="A", at=[1.0, 2.1], radius_m=10, status="ZERO_RESULTS", pano=None, t=0.2),
              dict(kind="pool", case="A", seq=4, status="OK", candidates=[dict(pano="p1", s_m=0.0)], chosen={"main": "p1"}, t=0.3),
              dict(kind="stations", case="A", seq=5, chosen={"main": "p1"}, heading=16.0, frames={"main": [0.0]}, t=0.4),
              dict(kind="frame", case="A", n=1, role="main", pitch=0.0, t=0.5),
              dict(kind="mask", case="A", n=1, role="main", pitch=0.0, file="cases/A/film/m.png", t=0.6),
              dict(kind="decision", case="A", step="view rule c1", value="MAIN", evidence={"role": "main"}, t=0.7),
              dict(kind="warp", case="A", role="main", file="cases/A/film/w.png", composition=1, t=0.8),
              dict(kind="merge", case="A", file="cases/A/film/g.png", composition=1, t=0.9)]
    data = tmp_path / "e.json"
    data.write_text(json.dumps(events), encoding="utf-8")
    done = subprocess.run(["node", str(script), str(data)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    st = json.loads(done.stdout)
    c = st["cases"]["A"]
    assert len(c["q"]) == 2 and c["pool"]["seq"] == 4 and c["stn"]["seq"] == 5
    assert [len(c[k]) for k in ("frames", "masks", "warps", "merges", "views")] == [1, 1, 1, 1, 1]
    assert [i for i, on in enumerate(c["stages"]) if on] == [1, 2, 3, 5]
    edges = [r["edge"] for r in st["rows"] if r.get("edge")]
    assert edges == ["Case A started", "Case A: 1 panorama found along the street", "Case A: stations chosen: main",
                     "Case A: views merged, composition 1"]
    assert st["order"] == ["A"]


# ---------------------------------------------------------------------- model steps in the film, selection view
def test_separation_picture_fills_the_target_and_outlines_it_in_both_cases():
    """Instances get one colour each, the central building is filled in the target colour only when the frame is not
    silent, and its outline is drawn always."""
    import numpy as np
    from ofs3.live_map import observe
    ins = np.zeros((40, 60), np.int32)
    ins[5:35, 5:25], ins[5:35, 30:55] = 1, 2
    central = ins == 1
    loud = observe.separation_picture(ins, central, False)
    quiet = observe.separation_picture(ins, central, True)
    assert loud.shape == (40, 60, 4) and loud.dtype == np.uint8
    assert tuple(loud[20, 15]) == tuple(observe.TARGET_EDGE_BGR) + (observe.TARGET_ALPHA,)
    assert tuple(quiet[20, 15][:3]) != tuple(observe.TARGET_EDGE_BGR) and quiet[20, 15][3] == observe.INSTANCE_ALPHA
    assert quiet[0, 0][3] == 0                                  # no building: fully transparent, the frame shows
    assert (quiet == np.array(observe.TARGET_EDGE_BGR + (255,), np.uint8)).all(axis=2).any()   # opaque outline


def test_frame_events_emit_frame_mask_and_separation_with_the_frame_height(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from ofs3.live_map import observe
    o = observe.Observer(tmp_path)
    labels = np.full((64, 64), 2, np.int16)
    ins = np.zeros((64, 64), np.int32)
    ins[:, 10:30], ins[:, 30:50] = 1, 2
    frame = SimpleNamespace(labels=labels, instances=ins, central=ins == 1, silent=False, k=2, verdict="COMPLETE")
    o._frame_events(dict(case="C", role="main", pitch=31.0, pano="p", heading=10.0), "x.jpg", frame)
    events = live_map.all_events(tmp_path)
    assert [e["kind"] for e in events] == ["frame", "mask", "separation"]
    assert events[1]["h"] == 64
    sep = events[2]
    assert sep["k"] == 2 and not sep["silent"] and sep["central_share"] == round(20 / 64, 3)
    assert (tmp_path / sep["file"]).is_file()


def test_registration_summary_keeps_the_numbers_the_film_draws():
    from ofs3.live_map import observe
    # The shape orthophoto/warp.py stage returns: registration.sides.<role>.<used fit> and registration.kept.
    rec = dict(status="OK", d_img_m=10.971, ppm=29.184, ye=12.04, yb=300.0, main_source="grid",
               registration=dict(kept=["plus_t"], sides={
                   "plus_t": dict(used="guided", guided=dict(inliers=58, matches=154, d_main_m=10.834)),
                   "minus_t": dict(used=None)}))
    got = observe.registration_summary(rec)
    assert got["status"] == "OK" and got["d_img_m"] == 10.97 and got["ppm"] == 29.18 and got["band_rows"] == [12.0, 300.0]
    assert got["sides"]["plus_t"] == dict(kept=True, used="guided", inliers=58, matches=154, d_main_m=10.83)
    assert got["sides"]["minus_t"]["kept"] is False and got["sides"]["minus_t"]["inliers"] is None


def test_street_and_area_estimates_run_the_cli_forms_and_never_the_purchase(monkeypatch, tmp_path):
    """Both sides are two street runs with --from= and --to=; an area is the run CLI with --radius-m on the typed name;
    every process started carries no purchase flag, and the purchase comes back as text."""
    street_line = ("40 points, 12 stations of pass 2024-06, 9 compositions after 3 duplicate mains; 108 to 135 frames, "
                   "0.756 to 0.945 USD if none is owned")
    area_line = ("0 addresses, 2 street sides: 30 survey frames, 0.21 USD to find the buildings; then 12 to 15 frames "
                 "for each building found; addresses alone 0 to 0 frames, 0.0 to 0.0 USD")
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        out = street_line if "street" in argv else area_line
        return subprocess.CompletedProcess(argv, 0, stdout=out + "\nnothing bought\n", stderr="")
    monkeypatch.setattr(live_map.subprocess, "run", fake_run)
    from ofs3.run import geocode
    monkeypatch.setattr(geocode, "search", lambda text, session: dict(lat=48.86, lon=2.34, label="Rue X", kind="street",
                                                                      score=0.9))
    got = live_map.selection_estimate(dict(kind="street", **{"from": [-48.1, 2.2], "to": [-48.2, 2.3]},
                                           sides=["left", "right"]), tmp_path)
    assert got["ok"] and [r["side"] for r in got["results"]] == ["left", "right"]
    assert "--from=-48.100000,2.200000" in calls[0] and "--to=-48.200000,2.300000" in calls[0]
    assert [c[c.index("--side") + 1] for c in calls] == ["left", "right"]
    assert got["results"][0]["numbers"]["hi"] == 135 and "--cap-frames 135" in got["results"][0]["purchase"]
    assert got["command"].count("python -m ofs3.run street") == 2
    got = live_map.selection_estimate(dict(kind="area", name="Rue X, Paris", radius_m=220), tmp_path)
    assert got["ok"] and got["centre"]["lat"] == 48.86 and not got["centre"]["one_building"]
    area = calls[-1]
    assert area[area.index("--radius-m") + 1] == "220" and area[-2:] == ["--", "Rue X, Paris"]
    assert "--radius-m 220" in got["results"][0]["purchase"]
    assert all(("--" + "buy") not in c for c in calls) and len(calls) == 3


def test_street_estimate_leaves_no_position_on_disk_and_returns_its_stations(monkeypatch, tmp_path):
    """run/street.py writes network.json with every panorama position into --out, the estimate included. The server runs it
    in a temporary folder: the map folder stays empty, the temporary folder is gone, and
    the stations come back in the answer only, with the off line distance used for the warning."""
    line = "2 points, 2 stations of pass 2024-06, 2 compositions after 0 duplicate mains; 10 to 12 frames, 0.07 to 0.084 USD if none is owned"
    seen = []

    def fake_run(argv, **kw):
        out = Path(argv[argv.index("--out") + 1])
        seen.append(out)
        out.mkdir(parents=True)
        (out / "network.json").write_text(json.dumps(dict(
            points=[dict(pano_id="a"), dict(pano_id=None)],
            stations=[dict(pano_id="a", lat=48.0, lon=2.0), dict(pano_id="b", lat=48.0003, lon=2.0005)])), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout=line + "\n", stderr="")
    monkeypatch.setattr(live_map.subprocess, "run", fake_run)
    got = live_map.selection_estimate(dict(kind="street", **{"from": [48.0, 2.0], "to": [48.0, 2.001]}, sides=["left"]),
                                      tmp_path)
    net = got["results"][0]["network"]
    assert got["ok"] and net["stations"] == [[48.0, 2.0], [48.0003, 2.0005]]
    assert net["points"] == 2 and net["points_without_panorama"] == 1
    assert 30 < net["max_off_line_m"] < 36            # 0.0003 deg of latitude is about 33 m off the east west line
    assert not seen[0].exists() and not tmp_path.is_relative_to(seen[0]) and not seen[0].is_relative_to(tmp_path)
    assert list(tmp_path.rglob("*")) == []            # nothing written into the map folder


def test_selection_estimate_refuses_what_the_cli_cannot_take(monkeypatch, tmp_path):
    monkeypatch.setattr(live_map.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    bad = [dict(kind="street", **{"from": [48, 2], "to": [48, 2]}, sides=["left"]),
           dict(kind="street", **{"from": [48, 2], "to": [48.1, 2]}, sides=["up"]),
           dict(kind="street", **{"from": [91, 2], "to": [48.1, 2]}, sides=["left"]),
           dict(kind="area", name="", radius_m=100),
           dict(kind="area", name="Rue X", radius_m=live_map.MAX_RADIUS_M + 1),
           dict(kind="buy"), ["not", "a", "dict"]]
    for body in bad:
        got = live_map.selection_estimate(body, tmp_path)
        assert not got["ok"] and got.get("error"), body


@unittest.skipUnless(shutil.which("node"), "node not on the path")
def test_page_state_files_separation_register_and_the_view_and_case_steps(tmp_path):
    block = PAGE_TEXT.split("// BEGIN pure")[1].split("// END pure")[0]
    script = tmp_path / "s.js"
    script.write_text("const C = {role: {main: 'main', plus_t: 'next', minus_t: 'previous'}};\n" + block +
                      "\nconst ev = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));\n"
                      "console.log(JSON.stringify(state(ev, ev.length)));\n", encoding="utf-8")
    events = [dict(kind="settings", frame_focal_px=320.0, principal_centre=True, t=0.0),
              dict(kind="case_start", case="A", point=[1.0, 2.0], t=0.0),
              dict(kind="separation", case="A", n=1, role="main", pitch=0.0, file="cases/A/film/s.png", k=2,
                   silent=False, central_share=0.3, t=0.1),
              dict(kind="decision", case="A", step="keep view", value=True, score=0.8, evidence={"role": "main"}, t=0.2),
              dict(kind="decision", case="A", step="occlusion height", value="LOW", evidence={"role": "main"}, t=0.3),
              dict(kind="decision", case="A", step="grid", value=1, evidence={"e_lo": -10.0, "e_top": 40.0}, t=0.4),
              dict(kind="register", case="A", composition=1, status="OK", sides={}, t=0.5)]
    data = tmp_path / "e.json"
    data.write_text(json.dumps(events), encoding="utf-8")
    done = subprocess.run(["node", str(script), str(data)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    st = json.loads(done.stdout)
    c = st["cases"]["A"]
    assert st["settings"]["frame_focal_px"] == 320.0
    assert [len(c[k]) for k in ("seps", "regs", "views", "steps")] == [1, 1, 2, 1]
    assert "settings" not in [r.get("kind") for r in st["rows"]]


def test_page_band_line_is_the_inverse_of_canvas_elevation_of_row():
    """The row the page draws for an elevation, put back through orthophoto/canvas.py elevation_of_row, gives the
    elevation again (centre column, the frame geometry of the settings event)."""
    from ofs3 import config
    from ofs3.orthophoto import canvas
    from ofs3.run import frames
    f, h = float(frames.FOV90_FOCAL_PX), 640
    hc = (h - 1) / 2 if config.PRINCIPAL_POINT_INDEX_CENTRE else h / 2
    assert "hc - f * Math.tan((e - m.pitch) * Math.PI / 180)" in PAGE_TEXT
    for pitch, e in ((0.0, 12.0), (31.0, 40.0), (62.0, 55.0)):
        row = hc - f * math.tan(math.radians(e - pitch))
        assert abs(canvas.elevation_of_row(row, h, f, pitch) - e) < 1e-9


if __name__ == "__main__":
    unittest.main(verbosity=1)


def test_run_from_the_map_is_follow_on_owned_frames_and_never_buys(monkeypatch, tmp_path):
    """A Run button on the map. The free part starts ``follow`` on
    owned frames in a child process: points with --owned INDEX, one street side with --owned-data DIR; an area, a
    street on both sides and a kind with no frames configured are refused with the reason, and no argument list started
    carries the purchase flag."""
    flag = "--" + "buy"
    idx, data = tmp_path / "index.json", tmp_path / "frames"
    none = live_map.Launcher(tmp_path)
    for body in (dict(kind="points", targets="48.85,2.35"), dict(kind="street", **{"from": [48.85, 2.35], "to": [48.86, 2.36]}, sides=["left"])):
        r = none.start(body)
        assert r["ok"] is False and "serve --" in r["error"]
    l = live_map.Launcher(tmp_path, owned=idx, data_dir=data)
    # A target shaped like the flag stays a positional input after "--" (as for the estimate): never read as an option.
    argv = l.run_argv(dict(kind="points", targets="48.85,2.35\n" + flag + "\n-1,2"), tmp_path / "r")
    assert argv == ["--owned", str(idx.resolve()), "--out", str(tmp_path / "r"), "--", "48.85,2.35", flag, "-1,2"]
    assert flag not in argv[:argv.index("--")]
    assert l.run_argv(dict(kind="street", **{"from": [48.85, 2.35], "to": [-48.86, 2.36]}, sides=["right"]), "R") == [
        "street", "--from=48.850000,2.350000", "--to=-48.860000,2.360000", "--side", "right", "--owned-data",
        str(data.resolve()), "--out", "R"]
    for body, word in ((dict(kind="street", **{"from": [1, 2], "to": [1, 3]}, sides=["left", "right"]), "one side"),
                       (dict(kind="street", **{"from": [1, 2]}, sides=["left"]), "both ends"),
                       (dict(kind="area", name="X", radius_m=100), "paid survey"),
                       (dict(kind="points", targets=""), "no valid target")):
        r = l.start(body)
        assert r["ok"] is False and word in r["error"], (body, r)
    started = []

    class FakeChild:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            kw["stdout"].write(b"live map at http://ofs3.localhost:8766/, following the run\nrun finished\n")
            kw["stdout"].flush()
            self.dead = False

        def poll(self):
            return 0 if self.dead else None

        def wait(self):
            return 0

        def terminate(self):
            self.dead = True
            started.append("terminated")
    monkeypatch.setattr(live_map.subprocess, "Popen", FakeChild)
    # A free run checks the key before any child (the run asks for it after follow has served its map).
    r = l.start(dict(kind="points", targets="48.85,2.35"))
    assert r["ok"] is False and r["error_code"] == "key_missing" and started == []
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    r = l.start(dict(kind="points", targets="48.85,2.35"))
    assert r["ok"] and r["url"] == "http://ofs3.localhost:8766/"
    cmd = started[0]
    assert cmd[1:5] == ["-m", "ofs3.live_map", "follow", "--map"] and flag not in cmd and "--owned" in cmd
    REAL_SLEEP(0.2)
    assert l.info()["finished"] is True and l.info()["running"] is False
    r = l.start(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.86, 2.36]}, sides=["left"]))
    assert r["ok"] and started[1] == "terminated" and flag not in started[2] and "--owned-data" in started[2]
    l.proc.terminate()                  # the reader thread of the child ends with it, and its log file is free again


def _settle(launcher, seconds=10.0):
    """Wait until the paid run the Launcher started has gone through its whole chain (the purchase
    child ends, a reader thread starts the replay child, whose address is read), stop that child and join its reader. Without it the
    test ended while a reader thread still held the ``replay`` callback; once monkeypatch was undone the callback reached the real
    ``subprocess.Popen`` and started a real detached ``show`` that kept running. The address is the signal, not ``finished``:
    only the replay child prints it, and a child of an earlier run can set ``finished`` of this one when it exits."""
    deadline = time.monotonic() + seconds
    while launcher.info()["url"] is None and time.monotonic() < deadline:
        REAL_SLEEP(0.02)
    assert launcher.info()["url"] is not None, launcher.info()
    launcher.proc.terminate()
    launcher._reader.join(seconds)
    assert not launcher._reader.is_alive()


def test_paid_run_needs_a_server_quote_and_a_confirmation_then_runs_to_the_end(monkeypatch, tmp_path):
    """Paid runs from the map: confirm the payment, then run to the end, on any machine. A paid run starts only on a token the server gave at a
    successful estimate, with the cap of that estimate (never a number from the page), after an explicit confirmation,
    with the Street View key present and no estimate running; each quote buys once. The frames go to <map>/frames when
    no --data-dir is given. The run CLI buys and composes to the end, then `show` replays it into a map. Fake children
    only: nothing is bought by this test."""
    flag = "--" + "buy"
    from ofs3.acquisition import http
    l = live_map.Launcher(tmp_path)
    answer = dict(ok=True, numbers=dict(lo=12, hi=15, usd_lo=0.084, usd_hi=0.105, survey=0, usd_survey=0.0))
    l.quote(dict(kind="points", targets=["48.85,2.35"]), answer)
    token = answer["run_token"]
    assert answer["run_cap"] == 15 and answer["run_usd"] == 0.105
    street = dict(ok=True, results=[dict(ok=True, side="left", numbers=dict(lo=126, hi=192, usd_lo=0.882, usd_hi=1.344)),
                                    dict(ok=False, side="right", numbers=None)])
    l.quote_selection(dict(kind="street", **{"from": [48.89, 2.35], "to": [48.891, 2.352]}, sides=["left", "right"]), street)
    assert street["results"][0]["run_cap"] == 192 and "run_token" not in street["results"][1]
    area = dict(ok=True, results=[dict(ok=True, numbers=dict(survey=30, usd_survey=0.21, lo=0, hi=0, usd_lo=0.0, usd_hi=0.0))])
    l.quote_selection(dict(kind="area", name="X", radius_m=100), area)
    assert "run_token" not in area["results"][0]

    started = []

    class FakeChild:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            self.show = "show" in cmd
            kw["stdout"].write(b"live map at http://ofs3.localhost:8767/ (also http://127.0.0.1:8767/)\n" if self.show
                               else b"12 frames bought\n")
            kw["stdout"].flush()
            self.dead = False

        def poll(self):
            return None if self.show and not self.dead else 0         # the replay keeps serving, the purchase has ended

        def wait(self):
            return 0

        def terminate(self):
            self.dead = True
            started.append("terminated")
    monkeypatch.setattr(live_map.subprocess, "Popen", FakeChild)
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    assert "estimate the cost first" in l.start(dict(token="0" * 16, confirm=True))["error"]
    assert "not confirmed" in l.start(dict(token=token))["error"]
    assert "not confirmed" in l.start(dict(token=token, confirm="yes"))["error"]
    with live_map._ESTIMATE_LOCK:
        assert "estimate is running" in l.start(dict(token=token, confirm=True))["error"]
    monkeypatch.setattr(http, "require_api_key", lambda: (_ for _ in ()).throw(RuntimeError("no key")))
    assert "Street View key" in l.start(dict(token=token, confirm=True))["error"]
    monkeypatch.undo()
    monkeypatch.setattr(live_map.subprocess, "Popen", FakeChild)
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    assert started == []
    r = l.start(dict(token=token, confirm=True, cap=99999))
    assert r["ok"] and r["paid"] and r["cap"] == 15
    buy = started[0]
    assert buy[1:4] == ["-m", "ofs3.run", flag] and buy[buy.index("--cap-frames") + 1] == "15"
    assert buy[buy.index("--data-dir") + 1] == str(tmp_path.resolve() / "frames") and buy[-2:] == ["--", "48.85,2.35"]
    for _ in range(50):
        if l.info()["finished"]:
            break
        REAL_SLEEP(0.05)
    show = started[1]
    assert show[1:4] == ["-m", "ofs3.live_map", "show"] and flag not in show
    assert show[show.index("--idle-s") + 1] == str(live_map_config.LIVE_MAP_IDLE_STOP_S)       # the replay stops by itself
    assert l.info()["finished"] is True and l.info()["url"] == "http://ofs3.localhost:8767/"
    assert "estimate the cost first" in l.start(dict(token=token, confirm=True))["error"]     # a quote buys once
    sq = street["results"][0]["run_token"]
    assert l.start(dict(token=sq, confirm=True))["ok"]
    sb = [c for c in started if isinstance(c, list) and "street" in c][0]
    assert sb[1:5] == ["-m", "ofs3.run", "street", flag] and sb[sb.index("--cap-frames") + 1] == "192"
    assert "--from=48.890000,2.350000" in sb and sb[sb.index("--side") + 1] == "left"
    _settle(l)


@unittest.skipUnless(shutil.which("node"), "node not on the path")
def test_every_inline_script_of_the_page_parses(tmp_path):
    """An apostrophe inside a single-quoted string ("a side's button") broke the whole page, and no test
    saw it, because the other node tests run only extracted functions. Every inline script must pass ``node --check``."""
    html = (LIVE_DIR / "page.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S)
    assert scripts
    for i, code in enumerate(scripts):
        f = tmp_path / ("inline_%d.js" % i)
        f.write_text(code, encoding="utf-8")
        done = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr[-800:]


# ------------------------------------------------------------------------------------------------------------- errors
# Every error the live map user can meet is shown in plain words, with its cause and what to do. Fake keys and fake children only.

from ofs3.live_map import errors as live_errors  # noqa: E402

FAKE_KEY = "FAKEKEY-not-real-123"

# Last lines printed by the real run CLI and street CLI, in process, with the metadata answers faked, and the
# refusals of follow.
CLI_LINES = {
    "key_missing": "ValueError: no API key: set OFS3_GSV_API_KEY or fill it in .env.local",
    "key_denied": "ofs3.geometry.street_direction.TransportFailure: street point 0: REQUEST_DENIED",
    "quota": "ofs3.geometry.street_direction.TransportFailure: street point 0: OVER_QUERY_LIMIT",
    "tls": "ofs3.geometry.street_direction.TransportFailure: street point 0: TLS_ERROR",
    "network": "ofs3.geometry.street_direction.TransportFailure: street point 0: NETWORK_ERROR",
    "geocode_failed": "ofs3.run.geocode.GeocodeError: {'q': 'rue de Test'}: no result",
    "cap_exceeded": "ofs3.acquisition.streetview.CapExceeded: 30 frames exceeds the cap of 15",
    "data_dir_locked": "ofs3.acquisition.streetview.DataDirLocked: another fetch is running on frames",
    "events_exist": "out/events.jsonl already holds events; follow into a new folder",
    "follow_refused": "follow needs --owned: it composes frames already bought",
    "missing_package": "ModuleNotFoundError: No module named 'truststore'",
    "memory": "MemoryError",
    "estimate_timeout": "TimeoutExpired: the estimate was stopped after 600 s",
    "port_busy": "OSError: [WinError 10048] Only one usage of each socket address is normally permitted",
}


def test_every_cli_error_line_is_classified_and_every_code_is_explained():
    for code, line in CLI_LINES.items():
        assert live_errors.classify("Traceback (most recent call last):\n  ...\n" + line) == code, (code, line)
    assert live_errors.classify("12 frames bought", "run_exit") == "run_exit"
    for code, entry in live_errors.CATALOGUE.items():
        assert set(entry) == {"title", "cause", "todo"} and all(entry.values()), code
        assert "'" not in "".join(entry.values()), code    # the house rule of the page text: no apostrophes
    assert {c for c, _ in live_errors.PATTERNS} <= set(live_errors.CATALOGUE)
    for _, p in live_errors.PATTERNS:     # the page compiles the same source in JavaScript: literal words only
        assert re.fullmatch(r"[A-Za-z0-9_ :|.-]+", p), p


def _calls(tree):
    import ast
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def test_every_error_of_the_server_goes_through_the_catalogue():
    """No ``error=`` / ``"error"`` answer is built outside ``errors.fail`` / ``errors.explained``, and every code
    named in server.py and observe.py is in the catalogue."""
    import ast
    named = set()
    for name in ("server.py", "observe.py"):
        tree = ast.parse((LIVE_DIR / name).read_text(encoding="utf-8"))
        for call in _calls(tree):
            f = call.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if fname in ("fail", "explained", "terminal_text", "Refusal"):
                if call.args and isinstance(call.args[0], ast.Constant):
                    named.add(call.args[0].value)
                continue
            assert not any(k.arg == "error" for k in call.keywords), (name, call.lineno, "error= outside errors.fail")
            if fname == "dict":
                # An answer that only gathers results (an area) carries the codes in each result; the station positions
                # answer names its code itself, next to its reason.
                assert any(k.arg in ("results", "error_code") for k in call.keywords) or not any(
                    k.arg == "ok" and isinstance(k.value, ast.Constant) and k.value.value is False
                    for k in call.keywords), (name, call.lineno, "ok=False outside errors.fail")
            if fname == "classify" and len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
                named.add(call.args[1].value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                assert not any(isinstance(k, ast.Constant) and k.value == "error" for k in node.keys), (name, node.lineno)
    assert named and named <= set(live_errors.CATALOGUE), named - set(live_errors.CATALOGUE)
    assert {"key_missing", "no_quote", "not_confirmed", "estimate_busy", "run_busy", "bad_selection", "no_panorama",
            "foreign_host", "port_busy", "events_exist", "follow_refused", "internal", "not_found"} <= named


def test_the_page_gets_the_catalogue_and_shows_one_error_box():
    page = (LIVE_DIR / "page.html").read_text(encoding="utf-8")
    assert "function errBox(" in page and "C.errors" in page and "C.errorPatterns" in page
    text = live_map.page_text()
    const = json.loads(text[text.index("const C = ") + 10:text.index(";\n", text.index("const C = "))].strip())
    assert const["errors"] == live_errors.CATALOGUE
    assert [list(p) for p in live_errors.PATTERNS] == const["errorPatterns"]


def test_an_estimate_past_the_time_limit_says_so(monkeypatch, tmp_path):
    def slow(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
    monkeypatch.setattr(live_map.subprocess, "run", slow)
    got = live_map.run_estimate(["48.85,2.35"], tmp_path)
    assert got["ok"] is False and got["error_code"] == "estimate_timeout" and "TimeoutExpired" in got["log"]
    got = live_map.selection_estimate(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.851, 2.351]}, sides=["left"]),
                                      tmp_path)
    assert got["results"][0]["error_code"] == "estimate_timeout"


def test_a_street_with_no_panorama_gets_no_quote(monkeypatch, tmp_path):
    line = ("18 points, 0 stations of pass , 0 compositions after 0 duplicate mains; 0 to 0 frames, 0.000 to 0.000 USD "
            "if none is owned")
    monkeypatch.setattr(live_map.subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout=line + "\n", stderr=""))
    body = dict(kind="street", **{"from": [48.85, 2.35], "to": [48.851, 2.351]}, sides=["left"])
    got = live_map.selection_estimate(body, tmp_path)
    r = got["results"][0]
    assert r["ok"] is False and r["error_code"] == "no_panorama" and r["purchase"] is None
    live_map.Launcher(tmp_path).quote_selection(body, got)
    assert "run_token" not in r


def test_estimate_failures_carry_their_code_and_never_the_key(monkeypatch, tmp_path):
    """A fake key in the environment; the fake run prints it inside a request URL and as a literal; no answer, page
    text or line kept for the page holds it."""
    monkeypatch.setenv("OFS3_GSV_API_KEY", FAKE_KEY)
    out = ("GET https://maps.googleapis.com/maps/api/streetview/metadata?location=48.85,2.35&key=%s\n"
           "key %s refused\n%s\n" % (FAKE_KEY, FAKE_KEY, CLI_LINES["key_denied"]))
    monkeypatch.setattr(live_map.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout=out,
                                                                                                   stderr=""))
    got = live_map.run_estimate(["48.85,2.35"], tmp_path)
    assert got["error_code"] == "key_denied" and FAKE_KEY not in json.dumps(got)
    street = live_map.selection_estimate(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.851, 2.351]},
                                              sides=["left", "right"]), tmp_path)
    assert [r["error_code"] for r in street["results"]] == ["key_denied", "key_denied"]
    assert FAKE_KEY not in json.dumps(street)
    assert FAKE_KEY not in live_map.page_text()


class _FakeChild:
    """A child that prints ``lines`` then exits with ``code`` (``None``: keeps serving)."""

    def __init__(self, lines, code, kw):
        self.code, self._done = code, False
        kw["stdout"].write("".join(lines).encode("utf-8"))      # the child's log file: no pipe
        kw["stdout"].flush()

    def poll(self):
        return self.code

    def wait(self):
        self._done = True
        return self.code if self.code is not None else 0

    def terminate(self):
        self._done = True


def test_a_run_that_exits_at_once_answers_at_once_with_its_cause(monkeypatch, tmp_path):
    """Earlier, the server waited RUN_URL_WAIT_S (60 s) for the address of a child that had already exited."""
    monkeypatch.setenv("OFS3_GSV_API_KEY", FAKE_KEY)
    lines = ["GET https://maps.googleapis.com/x?key=%s\n" % FAKE_KEY, CLI_LINES["follow_refused"] + "\n"]
    monkeypatch.setattr(live_map.subprocess, "Popen", lambda cmd, **kw: _FakeChild(lines, 2, kw))
    l = live_map.Launcher(tmp_path, owned=tmp_path / "index.json")
    t0 = time.perf_counter()
    r = l.start(dict(kind="points", targets="48.85,2.35"))
    assert time.perf_counter() - t0 < 10
    assert r["ok"] is False and r["error_code"] == "follow_refused" and r["code"] == 2
    assert FAKE_KEY not in json.dumps(r) and FAKE_KEY not in json.dumps(l.info())


def test_a_paid_run_that_ends_with_an_error_names_its_cause(monkeypatch, tmp_path):
    monkeypatch.setenv("OFS3_GSV_API_KEY", FAKE_KEY)
    l = live_map.Launcher(tmp_path)
    answer = dict(ok=True, numbers=dict(lo=12, hi=15, usd_lo=0.084, usd_hi=0.105, survey=0, usd_survey=0.0))
    l.quote(dict(kind="points", targets=["48.85,2.35"]), answer)
    lines = ["key=%s\n" % FAKE_KEY, CLI_LINES["cap_exceeded"] + "\n"]
    monkeypatch.setattr(live_map.subprocess, "Popen", lambda cmd, **kw: _FakeChild(lines, 1, kw))
    r = l.start(dict(token=answer["run_token"], confirm=True))
    assert r["ok"], r
    for _ in range(100):
        if l.info()["finished"]:
            break
        REAL_SLEEP(0.05)
    info = l.info()
    assert info["finished"] and info["error_code"] == "cap_exceeded", info
    assert "ended with code 1" in info["lines"][-1] and FAKE_KEY not in json.dumps(info)


def test_terminal_texts_explain_the_refusal():
    t = live_errors.terminal_text("port_busy", "Ports 8765 to 8774 were tried.")
    assert t.startswith("No free port. Ports 8765") and "Why: " in t and "What to do: " in t
    e = live_errors.explained("foreign_host", "foreign host or origin")
    assert e["ok"] is False and e["error"] == "foreign host or origin" and e["todo"].startswith("Open the address")
