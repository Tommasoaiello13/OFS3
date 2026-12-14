"""``python -m ofs3.live_map show|serve|replay|layers|follow|daemon`` (``daemon`` is started by ``ofs3.run``, see
``daemon.py``)."""
from .server import main

raise SystemExit(main())
