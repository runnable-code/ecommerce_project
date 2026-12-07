from skill_classifier.labels import LABELS, SkillCode, is_valid_label, normalize_label


def test_six_labels():
    assert len(LABELS) == 6
    assert SkillCode.NONE.value == "none"


def test_normalize_aliases():
    assert normalize_label("Order") == "order_service"
    assert normalize_label("物流") == "logistics_service"
    assert normalize_label("AGENT") == "none"
    assert normalize_label("unknown") == "none"


def test_is_valid_label():
    assert is_valid_label("after_sales_service")
    assert not is_valid_label("after_sales")
