from langgap.core.metrics import evaluate_predictions


def test_metrics_count_invalid_as_incorrect():
    metrics = evaluate_predictions(
        gold=["alarm_set", "weather_query"],
        predicted=["alarm_set", None],
        parse_statuses=["exact", "invalid"],
    )
    assert metrics["accuracy"] == 0.5
    assert metrics["invalid_rate"] == 0.5
    assert metrics["observed_gold_labels"] == 2

