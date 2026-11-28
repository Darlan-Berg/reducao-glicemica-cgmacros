import pandas as pd

from cgmacros.recommender.safety import assess_candidate_safety, history_tbr_pct


def test_assess_candidate_safety_blocks_carb_reduction_on_hypoglycemia():
    result = assess_candidate_safety(65.0, 0.0, "healthy", 80.0, 64.0, 1.0)

    assert result["safe"] is False
    assert "hypoglycemia_pre_meal" in result["flags"]


def test_assess_candidate_safety_limits_aggressive_reduction_on_low_glucose():
    result = assess_candidate_safety(80.0, 1.0, "healthy", 80.0, 56.0, 1.0)

    assert result["safe"] is False
    assert "low_pre_meal_glucose" in result["flags"]
    assert result["prefer_fiber_protein"] is True
    assert any("fibra/proteína" in note for note in result["notes"])


def test_assess_candidate_safety_flags_high_tbr_and_t2d():
    result = assess_candidate_safety(120.0, 6.0, "t2d", 80.0, 78.0, 1.0)

    assert result["safe"] is True
    assert "high_tbr_history" in result["flags"]
    assert result["prefer_fiber_protein"] is True
    assert "t2d_monitoring" in result["flags"]
    assert "não alterar medicação" in result["notes"]


def test_assess_candidate_safety_blocks_aggressive_reduction_on_high_tbr():
    result = assess_candidate_safety(120.0, 6.0, "healthy", 80.0, 75.0, 1.0)

    assert result["safe"] is False
    assert result["carb_reduction_pct"] > 0.05
    assert "high_tbr_history" in result["flags"]


def test_history_tbr_pct_uses_only_observed_values_before_timestamp():
    cgm = pd.DataFrame(
        {
            "subject": ["1", "1", "1", "1"],
            "timestamp": pd.to_datetime(
                [
                    "2026-11-27 08:00",
                    "2026-11-27 08:05",
                    "2026-11-27 08:10",
                    "2026-11-27 08:15",
                ]
            ),
            "dexcom": [60.0, 100.0, 120.0, 50.0],
            "libre": [None, None, None, None],
            "cgm_source": ["dexcom"] * 4,
            "cgm_mask": [1, 1, 1, 0],
        }
    )

    result = history_tbr_pct(cgm, "1", "2026-11-27 08:12")

    assert abs(result - 100.0 / 3.0) < 1e-9
