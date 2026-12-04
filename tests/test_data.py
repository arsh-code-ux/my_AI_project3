from backend.data import FEATURES, RISK_LABELS, TARGET, generate_demo_data


def test_demo_dataset_has_expected_schema_and_all_risk_groups():
    dataset = generate_demo_data(rows=1600, seed=7)

    assert dataset.columns.tolist() == FEATURES + [TARGET]
    assert dataset[TARGET].notna().all()
    assert set(dataset[TARGET].unique()) == set(RISK_LABELS)
    assert len(dataset) == 1600


def test_demo_dataset_rejects_too_few_rows():
    try:
        generate_demo_data(rows=20)
    except ValueError as error:
        assert "At least 80" in str(error)
    else:
        raise AssertionError("Expected small datasets to be rejected")