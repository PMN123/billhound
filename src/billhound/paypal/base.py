"""Gateway contract implemented by both the real sandbox client and the mock.

Every implementation MUST:
- return normalized `Invoice` models (see core.models for conventions),
- raise `PayPalError` for anything the caller could act on,
- never touch the PayPal LIVE API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.models import Invoice, InvoiceDraftInput


class PayPalError(Exception):
    """Normalized gateway error."""

    def __init__(
        self,
        message: str,
        *,
        name: str = "GATEWAY_ERROR",
        status_code: int = 0,
        debug_id: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.name = name
        self.status_code = status_code
        self.debug_id = debug_id

    def to_dict(self) -> dict:
        return {
            "error": self.name,
            "message": self.message,
            "status_code": self.status_code,
            "debug_id": self.debug_id,
        }


class PayPalGateway(ABC):
    """Operations Billhound needs from PayPal Invoicing v2."""

    mode: str = "unknown"  # "sandbox" | "demo"

    @abstractmethod
    def create_draft(self, draft: InvoiceDraftInput) -> Invoice: ...

    @abstractmethod
    def send(self, invoice_id: str) -> Invoice:
        """Send a DRAFT invoice to its recipient; returns the refreshed invoice."""

    @abstractmethod
    def remind(self, invoice_id: str, subject: str, note: str) -> None:
        """Send a reminder for a sent/unpaid invoice."""

    @abstractmethod
    def cancel(self, invoice_id: str, subject: str = "", note: str = "") -> None: ...

    @abstractmethod
    def get(self, invoice_id: str) -> Invoice: ...

    @abstractmethod
    def list_invoices(self) -> list[Invoice]:
        """All invoices, newest first."""

    @abstractmethod
    def record_payment(self, invoice_id: str, amount: str, method: str = "OTHER", note: str = "") -> Invoice:
        """Record an externally received payment; returns the refreshed invoice."""

    @abstractmethod
    def delete_draft(self, invoice_id: str) -> None: ...
