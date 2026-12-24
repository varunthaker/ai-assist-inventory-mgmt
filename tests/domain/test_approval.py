import pytest

from app.domain.approval import can_decide, check_order, required_approver


@pytest.mark.parametrize(
    "total, approver",
    [
        (0, "none"),
        (1000.00, "none"),
        (1000.01, "warehouse_manager"),
        (5000.00, "warehouse_manager"),
        (5000.01, "operations_director"),
        (25000, "operations_director"),
    ],
)
def test_required_approver_limits(total, approver):
    assert required_approver(total) == approver


def test_approved_supplier_has_no_value_limit():
    check = check_order(total_value=12000, supplier_status="approved")
    assert check.allowed is True
    assert check.required_approver == "operations_director"
    assert check.reasons == []


def test_trial_supplier_limit():
    assert check_order(2500.00, "trial").allowed is True
    blocked = check_order(2500.01, "trial")
    assert blocked.allowed is False
    assert "2,500" in blocked.reasons[0]


def test_probation_supplier_limit():
    assert check_order(1000.00, "probation").allowed is True
    blocked = check_order(1000.01, "probation")
    assert blocked.allowed is False
    assert "1,000" in blocked.reasons[0]


def test_unknown_status_and_negative_value_rejected():
    with pytest.raises(ValueError):
        check_order(100, "banned")
    with pytest.raises(ValueError):
        required_approver(-1)


@pytest.mark.parametrize(
    "role, required, allowed",
    [
        ("staff", "none", True),
        ("staff", "warehouse_manager", False),
        ("staff", "operations_director", False),
        ("warehouse_manager", "none", True),
        ("warehouse_manager", "warehouse_manager", True),
        ("warehouse_manager", "operations_director", False),
        ("operations_director", "none", True),
        ("operations_director", "warehouse_manager", True),
        ("operations_director", "operations_director", True),
    ],
)
def test_who_may_decide_an_order(role, required, allowed):
    assert can_decide(role, required) is allowed


def test_order_without_required_approver_needs_the_director():
    assert can_decide("warehouse_manager", None) is False
    assert can_decide("operations_director", None) is True


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        can_decide("intern", "none")
