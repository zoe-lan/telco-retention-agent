import numpy as np
import pandas as pd
import pytest

from retention import business
from retention.config import BusinessAssumptions
from retention.data import DataValidationError, clean, load_raw
from retention.features import FEATURES, add_features, model_matrix

A = BusinessAssumptions(horizon_months=12, contribution_margin=0.5, save_rate=0.25, discount_pct=0.2,
                        offer_months=3, contact_cost=5.0)


# ----------------------------------------------------------------------------- data
def test_clean_fixes_blank_total_charges_without_dropping_rows():
    df, rep = clean(load_raw())
    assert len(df) == rep.n_rows_raw == 7043
    assert df["TotalCharges"].isna().sum() == 0
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert all(c["passed"] for c in rep.hard_checks)


def test_hard_check_stops_pipeline_on_unknown_category():
    raw = load_raw().head(50).copy()
    raw.loc[0, "Contract"] = "Lifetime"
    with pytest.raises(DataValidationError):
        clean(raw)


def test_hard_check_stops_pipeline_on_duplicate_ids():
    raw = load_raw().head(50).copy()
    raw.loc[1, "customerID"] = raw.loc[0, "customerID"]
    with pytest.raises(DataValidationError):
        clean(raw)


def test_model_matrix_has_stable_categories_and_no_protected_attributes():
    df, _ = clean(load_raw())
    df = add_features(df)
    a, b = model_matrix(df.head(5)), model_matrix(df.tail(5))
    assert list(a["Contract"].cat.categories) == list(b["Contract"].cat.categories)
    assert "gender" not in FEATURES and "SeniorCitizen" not in FEATURES


# ----------------------------------------------------------------------------- economics
def test_expected_net_value_matches_hand_calculation():
    # m = $100: V = 100*12*0.5 = 600, D = 100*0.2*3 = 60, c = 5
    # p = 0.5: 0.5*0.25*(600-60) - 0.5*60 - 5 = 67.5 - 30 - 5 = 32.5
    assert business.expected_net_value([0.5], [100.0], A)[0] == pytest.approx(32.5)


def test_break_even_probability_gives_zero_net_value():
    p = business.break_even_probability(100.0, A)
    assert business.expected_net_value([p], [100.0], A)[0] == pytest.approx(0, abs=1e-9)


def test_break_even_save_rate_gives_zero_net_value():
    p, m = np.array([0.6, 0.3, 0.8]), np.array([70.0, 90.0, 50.0])
    s = business.break_even_save_rate(p, m, A)
    a2 = BusinessAssumptions(**{**A.to_dict(), "save_rate": s})
    assert business.expected_net_value(p, m, a2).sum() == pytest.approx(0, abs=1e-6)


def test_offering_everyone_a_discount_loses_money_on_a_mostly_loyal_base():
    p, m = np.full(100, 0.05), np.full(100, 70.0)
    assert business.expected_net_value(p, m, A).sum() < 0


def test_campaign_budget_is_respected():
    book = pd.DataFrame({"customerID": [f"c{i}" for i in range(200)],
                         "churn_probability": np.linspace(0.05, 0.9, 200), "MonthlyCharges": 80.0})
    r = business.simulate_campaign(book, A, budget=2000)
    assert r["expected_cost"] <= 2000
    assert 0 < r["customers_targeted"] < 200


def test_pilot_sample_size_is_textbook_value():
    # Two-proportion test, 0.60 vs 0.45, alpha 0.05, power 0.8 -> about 170 per arm.
    r = business.pilot_sample_size(0.60, 0.25)
    assert 160 <= r["per_arm"] <= 180
