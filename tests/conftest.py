from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from billhound.core.models import Invoice, InvoiceItem
from billhound.core.store import Store


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "test.db")


def make_invoice(
    *,
    id: str = "INV-1",
    number: str = "0001",
    status: str = "SENT",
    client_name: str = "Acme Co",
    client_email: str = "billing@acme.test",
    total: str = "800.00",
    due_amount: str | None = None,
    issue_date: date = date(2026, 10, 1),
    due_date: date | None = date(2026, 10, 15),
    paid_at: datetime | None = None,
) -> Invoice:
    return Invoice(
        id=id,
        number=number,
        status=status,
        client_name=client_name,
        client_email=client_email,
        currency="USD",
        total=total,
        due_amount=total if due_amount is None else due_amount,
        issue_date=issue_date,
        due_date=due_date,
        items=[InvoiceItem(name="Work", quantity="1", unit_amount=total)],
        paid_at=paid_at,
    )


@pytest.fixture()
def utc():
    def _at(y, m, d, hh=12):
        return datetime(y, m, d, hh, tzinfo=timezone.utc)

    return _at
