"""Command line for module 1a: ``python -m ofs3.acquisition survey | plan | fetch --yes``.

A thin wrapper over the library, with no logic of its own: it parses arguments, loads a request file, builds
one session, calls ``metadata`` / ``streetview`` / ``owned`` and prints counts. ``fetch`` refuses to buy
unless ``--yes`` is given. A fourth subcommand, ``import-owned <manifest> <image_dir>``, registers frames bought
earlier (``owned.import_manifest``) and needs no API key. The API key comes from the environment, ``.env.local``
or ``.env`` (``http.get_api_key``) and is never printed.

Request file (JSON): ``{"views": [{pano_id, heading_deg, pitch_deg, fov_deg, size, heading_reference,
requested_lat?, requested_lon?, requested_radius_m?, caller?}]}``, the same list bare, or
``{"profile": name, "inputs": [...]}`` (see ``streetview.expand`` and ``config.PROFILES``).

Workflow: survey (free metadata) -> plan (priced) -> fetch --yes.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .. import config
from . import http, metadata, owned, streetview


def load_views(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "profile" in data:
        return streetview.expand(data["profile"], data["inputs"])
    views = []
    for item in data if isinstance(data, list) else data["views"]:
        item = dict(item)
        caller = item.pop("caller", {})
        views.append(streetview.View(**item, caller_fields=caller))
    return views


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m ofs3.acquisition", description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", help=f"images, sidecars and ledger (default: ${config.ENV_DATA_DIR})")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("survey", "free metadata for every panorama of the request file"),
                       ("plan", "priced plan: frames to buy, owned, withdrawn"),
                       ("fetch", "buy the plan (needs --yes)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("requests", help="request file (JSON)")
        if name == "fetch":
            p.add_argument("--yes", action="store_true", help="confirm the purchase")
            p.add_argument("--cap", type=int, default=config.IMAGE_CAP, help="cap on paid attempts in the ledger")
            p.add_argument("--workers", type=int, default=None, help="parallel paid workers")
            p.add_argument("--break-lock", action="store_true",
                           help="replace a stale fetch lock (prints [FALLBACK ALERT]); only if no other fetch is running")
    p = sub.add_parser("import-owned", help="register frames bought earlier, read from a manifest, no copy")
    p.add_argument("manifest")
    p.add_argument("image_dir")
    p.add_argument("--entries-key", default="images")
    p.add_argument("--assume-fov", type=float, default=None)
    p.add_argument("--assume-size", default=None)
    p.add_argument("--heading-reference", default="unknown", choices=config.HEADING_REFERENCES)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    data_dir = http.get_data_dir(args.data_dir)
    if args.command == "import-owned":
        report = owned.import_manifest(args.manifest, args.image_dir, data_dir, entries_key=args.entries_key,
                                       default_fov=args.assume_fov, default_size=args.assume_size,
                                       heading_reference=args.heading_reference)
        print(json.dumps(report))
        return 0
    views = load_views(args.requests)
    key = http.cli_api_key()
    session = http.make_session(max(getattr(args, "workers", None) or 0, config.FETCH_WORKERS, config.METADATA_WORKERS))
    if args.command == "survey":
        results = metadata.by_pano_many([v.pano_id for v in views], session, api_key=key)
        print("panoramas:", dict(Counter(r["status"] for r in results.values())), "(metadata is free)")
        return 0
    pl = streetview.plan(views, data_dir, session=session, api_key=key)
    refs = Counter(v.heading_reference for v in pl["to_buy"])
    print(f"to buy {pl['n']}  owned {len(pl['owned'])}  duplicates {pl['duplicates']}  withdrawn {len(pl['withdrawn'])}  "
          f"replan {len(pl['replan'])}  unverified {len(pl['unverified'])}  known no-imagery {len(pl.get('no_imagery', []))}  "
          f"list price {pl['usd']:.3f} USD (upper bound with retries, up to {config.MAX_ATTEMPTS} attempts per frame: "
          f"{pl.get('usd_upper_bound', pl['usd']):.3f} USD)  paid attempts so far {streetview.ledger_count(data_dir)}")
    for key_, reason in pl.get("replan_reasons", {}).items():
        print(f"replan {key_}: {reason}")
    if set(refs) - {"true_north"}:
        print(f"[FALLBACK ALERT] heading reference of the frames to buy: {dict(refs)} (not all true_north)")
    if args.command == "plan":
        return 0
    try:
        sidecars = streetview.fetch(pl, session=session, data_dir=data_dir, cap=args.cap, api_key=key,
                                    confirm=args.yes, max_workers=args.workers, break_lock=args.break_lock)
    except streetview.ConfirmationRequired:
        print("not confirmed: nothing bought; run again with --yes")
        return 2
    except streetview.CapExceeded as exc:
        print(f"[STOP] {exc}: nothing bought")
        return 3
    except streetview.DataDirLocked as exc:
        print(f"[STOP] {exc}: nothing bought")
        return 4
    print("result:", dict(Counter(s["status"] for s in sidecars)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
