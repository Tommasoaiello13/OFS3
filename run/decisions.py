"""One line per decision of a run: what was decided, from what, with what score."""
import json


def note(log, step, value, source, score=None, **evidence):
    """Append a decision to the list ``log``. ``source`` names the rule or the module; ``score`` is its number, when it
    has one; ``evidence`` holds what the rule read."""
    log.append(dict(step=step, value=value, source=source, score=score, evidence=evidence))


def write(log, path):
    """The decisions of one target as json lines, in the order they were taken."""
    with open(path, "w", encoding="utf-8") as out:
        for line in log:
            out.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
