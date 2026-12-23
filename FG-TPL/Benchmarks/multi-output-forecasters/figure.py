"""The joint local biplot of the adopted forecaster.  PYTHONPATH=../../../src:../../../../../paper/scripts python figure.py"""
import sys

import explain as ex
import numpy as np

sys.path.insert(0, str(ex.HERE.parent / "evidence-joint-biplot"))
import figure_joint as fj


def load(name, reader):
    """Stored cases and readings, with the contributions of the adopted forecaster four quarters ahead."""
    P, said, _, events = ex.st.load(name, reader)
    e = ex.load()
    phi = ex.READ["four_quarters"](e["phi"])
    i, _, doc = ex.with_reports(e, phi, name, reader)
    return [c | {"shap": phi[k], "target": float(e["y"][k, 3]), "forecast": float(e["forecast"][k, 3])} for k, c in zip(i, P)], np.asarray(said), doc, events


if __name__ == "__main__":
    fj.main(load, ex.HERE)
