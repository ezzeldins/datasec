import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parent / "real_data_test" / "src"), str(HERE / "src")]
import numpy as np

from check import SCORES
from evaluate_checks import fitted
from score import load

TARGET = HERE.parent / "secure-rag" / "security"


def numbers_of(fit):
    scaler, regression = fit.model[0], fit.model[-1]
    return dict(scores=SCORES, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), weights=regression.coef_[0].tolist(),
                bias=float(regression.intercept_[0]), harmless=np.quantile(fit.harmless, np.linspace(0, 1, 1001)).round(5).tolist(), **fit.cuts)


def main():
    (TARGET / "check_model.json").write_text(json.dumps({name: numbers_of(fitted("trained", arabic=name == "arabic")) for name in ("english", "arabic")}))
    background = [dict(id=f"background {d['id']}", level="PUBLIC", source=d["title"], text="\n".join(d["text"]))
                  for d in load("frus.json") if d["marking"] == "Unclassified"]
    (TARGET / "background.json").write_text(json.dumps(background, ensure_ascii=False, indent=1), encoding="utf-8")
    print("exported to", TARGET)


if __name__ == "__main__":
    main()
