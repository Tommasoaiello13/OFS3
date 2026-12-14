"""Views of an ofs3 run folder: one contract file per case, tables with coordinates, the console log.

The subpackage imports nothing from the rest of ``ofs3`` (standard library, numpy, Pillow and matplotlib only),
so another tool can vendor it or ignore it. It never writes ``orthophoto.png``, ``product.npz`` or ``run_record.json`` of a
run; only ``synthetic.make_run`` writes them, into a drawn run folder for the tests.
"""
SCHEMA = "ofs3.facade/1"
