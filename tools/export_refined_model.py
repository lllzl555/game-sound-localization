"""Export the modal inner-selected pipeline, calibrated on all development files.

This final model is for NEW inputs. Reported accuracy remains the study's outer
held-out predictions, never the fit error on these calibration files.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sound_localization.refinement import lateral_gain_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.study / "protocol.json").read_text(encoding="utf-8"))
    samples = json.loads((args.study / "samples.json").read_text(encoding="utf-8"))["included"]
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in (args.study / "folds/adaptation").glob("*.json")]
    choices = Counter(json.dumps(f["selected_option"], sort_keys=True) for f in folds)
    option = json.loads(choices.most_common(1)[0][0])
    use_gain = sum(f["use_lateral_gain"] for f in folds) > len(folds) / 2
    with np.load(args.study / "label_free_cache.npz", allow_pickle=False) as cache:
        options = json.loads(str(cache["options"]))
        index = options.index(option)
        raw = cache["predictions"][index, :, 0]
    truth = np.array([s["angle_deg"] for s in samples])
    gain = lateral_gain_fit(raw, truth) if use_gain else 1.
    hrtf = protocol["hrtf_models"][option["model_index"]]
    saved = {"schema_version": 1, "algorithm": "spectral_continuous_hrtf_calibrated", "sample_rate": 48000,
             "model_file": option["model_file"], "model_sha256": hrtf["sofa_sha256"],
             "config": protocol["config"], "spectral_weight": option["spectral_weight"],
             "lateral_gain": gain, "mode": option["mode"], "hrtf": hrtf,
             "training_sessions": [s["session"] for s in samples], "development_study": str(args.study.resolve()),
             "selection_rule": "modal pipeline selected by inner folds of direction-held-out evaluation",
             "outer_folds_agreeing_on_pipeline": choices.most_common(1)[0][1], "outer_folds": len(folds),
             "accuracy_reference": "study outer held-out estimates; final model is fitted to all 24 development files",
             "reference_uncertainty": "nominal angle labels have unquantified few-degree placement errors"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(saved, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output.resolve()), "option": option, "lateral_gain": gain,
                      "folds_agreeing": choices.most_common(1)[0][1]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
