"""An engineering fixture is not a measurement of mismatch risk."""


def render(record):
    return {"mode": record["mode"], "verdict": conclusion(record)}


def conclusion(record):
    return "not_evaluated"


def conclusions(record):
    return [conclusion(record)]


def objective(record):
    raise ValueError("No objective is estimable from a plan or engineering fixture")
