"""Gateway contract implemented by both the real sandbox client and the mock.

Every implementation MUST:
- return normalized `Invoice` models (see core.models for conventions),
- raise `PayPalError` for anything the caller could act on,
- never touch the PayPal LIVE API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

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


@dataclass(frozen=True)
class WebhookVerification:
    """Whether one webhook delivery is genuine, and who vouched for it."""

    verified: bool
    method: str  # "paypal" (PayPal's postback API) | "simulator" (in-process marker)
    reason: str = ""  # why not: goes into the 400 body and the log line


class PayPalGateway(ABC):
    """Operations Billhound needs from PayPal Invoicing v2."""

    mode: str = "unknown"  # "sandbox" | "demo"
    #: How this gateway checks webhook deliveries, as /api/status reports it:
    #: "paypal", "unconfigured" (sandbox without PAYPAL_WEBHOOK_ID), "simulator".
    webhook_verification: str = "unsupported"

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

    def verify_webhook(self, headers: Mapping[str, str], body: bytes) -> WebhookVerification:
        """Did this webhook delivery really come from PayPal (or this simulator)?

        ``body`` is the request body exactly as received. Raises ``PayPalError``
        only when the answer cannot be had right now (PayPal unreachable), so
        the caller can ask PayPal to redeliver instead of refusing for good.
        """
        return WebhookVerification(False, self.mode, "this gateway cannot verify webhooks")
