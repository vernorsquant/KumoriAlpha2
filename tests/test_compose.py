import numpy as np

from kumori.compose import average_schedules, _sharpe


def _row(d, w):
    return {"decision_date": d, "trade_date": d, "weights": w}


def test_average_of_one_schedule_is_itself():
    s = [_row("2020-01-02", {"A": 0.5, "B": -0.5}), _row("2020-02-03", {"A": -0.25, "C": 0.25})]
    assert average_schedules([s]) == s


def test_average_nets_opposite_positions_and_halves_single_ones():
    a = [_row("2020-01-02", {"A": 0.4, "B": -0.4})]
    b = [_row("2020-01-02", {"A": -0.4, "C": 0.2})]
    out = average_schedules([a, b])[0]["weights"]
    assert "A" not in out                      # +0.4 and -0.4 cancel
    assert out == {"B": -0.2, "C": 0.1}


def test_average_keeps_dates_sorted_and_handles_missing_dates():
    a = [_row("2020-02-03", {"A": 1.0})]
    b = [_row("2020-01-02", {"B": 1.0})]
    out = average_schedules([a, b])
    assert [r["decision_date"] for r in out] == ["2020-01-02", "2020-02-03"]
    assert out[0]["weights"] == {"B": 0.5} and out[1]["weights"] == {"A": 0.5}


def test_sharpe_of_constant_series_is_zero():
    assert _sharpe(np.full(100, 0.001)) == 0.0
