from src.constants import NIH_LABELS, SHARED_TARGETS


def test_nih_labels_count_and_order() -> None:
    expected = (
        "Atelectasis",
        "Cardiomegaly",
        "Effusion",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pneumonia",
        "Pneumothorax",
        "Consolidation",
        "Edema",
        "Emphysema",
        "Fibrosis",
        "Pleural_Thickening",
        "Hernia",
    )
    assert len(NIH_LABELS) == 14
    assert tuple(NIH_LABELS) == expected


def test_shared_targets_count_and_nih_label_membership() -> None:
    assert len(SHARED_TARGETS) == 9
    nih_set = set(NIH_LABELS)
    for target_name, spec in SHARED_TARGETS.items():
        nih_labels = spec["nih_labels"]
        assert len(nih_labels) >= 1, f"{target_name} must map from at least 1 NIH label"
        for label in nih_labels:
            assert label in nih_set, f"{label} in {target_name} is not in NIH_LABELS"
        assert isinstance(spec["vin_class"], str) and spec["vin_class"]
