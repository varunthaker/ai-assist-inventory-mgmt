"""Update the demand forecasts, then show what to order.

Run from the repository root, after scripts/seed_demo_data.py:

    python -m scripts.update_forecasts

Saves the next 28 days of forecasts per product to Supabase, then prints the
order suggestions -- it does not create any orders. Reorder point and safety
stock are set per product; see app/domain/reorder.py for the rules.
"""

from app.services.replenishment import plan_replenishment, update_forecasts


def main() -> None:
    print("Forecasts updated (from the last 8 weeks of sales):")
    for f in update_forecasts():
        if not f.saved_days:
            print(f"  {f.sku:13} not updated: {f.note}")
            continue
        print(f"  {f.sku:13} {f.saved_days} days saved, {f.total / f.saved_days:5.1f} per day on average")

    print("\nWhat to order now (suggestions only, nothing is created):")
    print(f"  {'sku':13} {'stock':>5} {'on order':>8} {'ROP':>4} {'order':>5} {'EUR':>8}  approver")
    for p in plan_replenishment():
        rop = "-" if p.reorder_point is None else p.reorder_point
        if not p.needs_order:
            note = f"  ({p.reasons[0]})" if p.reasons else ""
            print(f"  {p.sku:13} {p.on_hand:5} {p.on_order:8} {rop:>4}     -        -  ok{note}")
            continue
        value = f"{p.total_value:8.2f}" if p.total_value is not None else "       -"
        verdict = p.required_approver or "-"
        if not p.allowed:
            verdict += "  NOT ALLOWED: " + "; ".join(p.reasons)
        print(f"  {p.sku:13} {p.on_hand:5} {p.on_order:8} {rop:>4} {p.quantity:5} {value}  {verdict}")


if __name__ == "__main__":
    main()
