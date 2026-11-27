from cgmacros.models.json_utils import from_json_text
from cgmacros.recommender.evaluation import _eligible, summarize_records, write_evaluation


def records() -> list[dict]:
    return [
        {
            "observed_iauc": 1100.0,
            "baseline_prediction": 1000.0,
            "delta": 100.0,
            "delta_pct": 0.10,
            "calorie_ratio": 1.0,
            "changed_groups": 1,
            "total_changes": 1,
            "safe": True,
        },
        {
            "observed_iauc": 480.0,
            "baseline_prediction": 500.0,
            "delta": 50.0,
            "delta_pct": 0.05,
            "calorie_ratio": 0.95,
            "changed_groups": 2,
            "total_changes": 3,
            "safe": False,
        },
    ]


def test_summarize_records_computes_comparable_metrics():
    result = summarize_records(records())

    assert result["groups"] == 2
    assert result["safe_rate"] == 0.5
    assert result["mean_predicted_reduction"] == 75.0
    assert result["median_predicted_reduction"] == 75.0
    assert result["mean_relative_reduction"] == 0.075
    assert result["mean_calorie_deviation_pct"] == 2.5
    assert result["mean_changed_groups"] == 1.5
    assert result["mean_total_changes"] == 2.0
    assert result["observed_iauc_mae"] == 60.0


def test_summarize_records_records_evaluated_groups():
    result = summarize_records(records(), evaluated_groups=4)

    assert result["evaluated_groups"] == 4
    assert result["eligible_rate"] == 0.5


def test_eligible_requires_safe_and_minimum_reduction():
    safe, unsafe = records()

    assert _eligible(safe, 0.05)
    assert not _eligible(unsafe, 0.05)
    assert not _eligible(unsafe, -1.0)


def test_summarize_records_handles_empty_input():
    result = summarize_records([])

    assert result["groups"] == 0
    assert result["safe_rate"] == 0.0
    assert result["mean_predicted_reduction"] is None


def test_write_evaluation_uses_strict_json(tmp_path):
    payload = {
        "strategies": {"model": summarize_records(records())},
        "comparison": {"best_heuristic": "carbs_20"},
    }
    path = tmp_path / "recommender_evaluation.json"

    write_evaluation(payload, path)

    assert from_json_text(path.read_text(encoding="utf-8")) == payload
