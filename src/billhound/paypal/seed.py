"""Demo seed data: four clients with distinct payment personalities, so the
dashboard, risk grades and chase queue are alive on first launch.

All dates are relative to the demo clock's *today*, so the story holds no
matter when the app is first run.
"""

from __future__ import annotations

from datetime import timedelta

from ..core.clock import Clock
from ..core.models import (
    Invoice,
    InvoiceItem,
    STATUS_PAID,
    STATUS_SENT,
    fmt_money,
)
from .mock import MockPayPal


def _item(name: str, amount: str, qty: str = "1") -> InvoiceItem:
    return InvoiceItem(name=name, quantity=qty, unit_amount=amount)


def seed_demo_data(gateway: MockPayPal, clock: Clock) -> int:
    """Populate the mock with a believable freelancer book. Returns count."""
    today = clock.today()

    def day(n: int):
        return today + timedelta(days=n)

    def dt(n: int):
        return clock.now() + timedelta(days=n)

    rows: list[Invoice] = []

    def add(
        number: str,
        client: tuple[str, str],
        items: list[InvoiceItem],
        issued: int,
        due: int,
        *,
        status: str = STATUS_SENT,
        paid_on: int | None = None,
        note: str = "",
    ) -> None:
        total = fmt_money(sum(float(i.unit_amount) * float(i.quantity) for i in items))
        inv = Invoice(
            id=f"MOCK-{number}",
            number=number,
            status=status,
            client_name=client[0],
            client_email=client[1],
            currency="USD",
            total=total,
            due_amount="0.00" if status == STATUS_PAID else total,
            issue_date=day(issued),
            due_date=day(due),
            items=items,
            note=note,
            created_at=dt(issued),
            paid_at=dt(paid_on) if paid_on is not None else None,
            pay_link=f"https://demo.billhound.invalid/pay/MOCK-{number}",
        )
        rows.append(inv)

    maple = ("Maple & Co", "accounts@mapleco.test")
    acme = ("Acme Studios", "billing@acmestudios.test")
    nimbus = ("Nimbus Labs", "ap@nimbuslabs.test")
    juniper = ("Juniper Design", "hello@juniperdesign.test")

    # Maple & Co — the dream client: pays early, has one current invoice.
    add("1001", maple, [_item("Brand refresh — phase 1", "1200.00")],
        issued=-55, due=-25, status=STATUS_PAID, paid_on=-28)
    add("1002", maple, [_item("Brand refresh — phase 2", "1400.00")],
        issued=-30, due=0, status=STATUS_PAID, paid_on=-4)
    add("1003", maple, [_item("Monthly retainer — design support", "600.00")],
        issued=-5, due=25)

    # Acme Studios — habitually ~10 days late; one invoice overdue now.
    add("1004", acme, [_item("Landing page build", "950.00")],
        issued=-70, due=-40, status=STATUS_PAID, paid_on=-32)
    add("1005", acme, [_item("Email template pack", "450.00", "1")],
        issued=-50, due=-20, status=STATUS_PAID, paid_on=-8)
    add("1006", acme, [_item("Webflow migration", "800.00")],
        issued=-40, due=-10,
        note="Thanks again — let me know if the team needs anything else!")

    # Nimbus Labs — the problem child: pays very late, two overdue now.
    add("1007", nimbus, [_item("API integration sprint", "2100.00")],
        issued=-90, due=-60, status=STATUS_PAID, paid_on=-35)
    add("1008", nimbus, [_item("Dashboard prototype", "1750.00")],
        issued=-55, due=-25)
    add("1009", nimbus, [_item("Bug-fix retainer — September", "400.00")],
        issued=-78, due=-48)

    # Juniper Design — brand new client, first invoice just went out.
    add("1010", juniper, [_item("Illustration set (6 spots)", "720.00")],
        issued=-2, due=12)

    for inv in rows:
        gateway._put(inv)

    # Keep the mock's invoice-number counter ahead of the seeds.
    with gateway._conn() as conn:
        conn.execute(
            "INSERT INTO mock_kv(key,value) VALUES('counter','1010') "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        )
    return len(rows)
