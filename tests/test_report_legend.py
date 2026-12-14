"""The legend of the class map in ``report`` is a copy of the pipeline's names: this test compares the two sources.

Both files are read as text and parsed, so the test imports neither the pipeline nor a model."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def literal(path, name):
    """The value of the module level assignment ``name = <literal>`` in a python source."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("%s not assigned in %s" % (name, path.name))


def test_report_legend_equals_the_class_names_of_the_grade():
    names = literal(PKG / "orthophoto" / "grade.py", "CLASS_NAMES")
    legend = literal(PKG / "report" / "facade.py", "LEGEND")
    assert legend == {str(k): v for k, v in names.items()}
