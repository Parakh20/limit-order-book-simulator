"""Order dataclass for the limit order book.

All price/quantity arithmetic uses ``decimal.Decimal`` to avoid the
floating-point rounding errors that corrupt exchange matching logic.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal

VALID_SIDES = ("bid", "ask")
VALID_ORDER_TYPES = ("limit", "market")
VALID_STATUSES = ("open", "partial", "filled", "cancelled")


def _now_ms() -> float:
    """Current epoch time in milliseconds."""
    return time.time() * 1000.0


@dataclass
class Order:
    """A single resting or incoming order.

    Attributes
    ----------
    order_id: unique id (uuid4 hex)
    timestamp: epoch milliseconds (used for time priority)
    side: 'bid' or 'ask'
    order_type: 'limit' or 'market'
    price: limit price as Decimal (ignored for market orders)
    quantity: total order size as Decimal
    filled_qty: cumulative filled size as Decimal
    status: 'open' | 'partial' | 'filled' | 'cancelled'
    trader_id: id of the submitting trader/strategy
    """

    order_id: str
    timestamp: float
    side: str
    order_type: str
    price: Decimal
    quantity: Decimal
    trader_id: str
    filled_qty: Decimal = field(default_factory=lambda: Decimal("0"))
    status: str = "open"

    def __post_init__(self) -> None:
        if self.side not in VALID_SIDES:
            raise ValueError(f"side must be one of {VALID_SIDES}, got {self.side!r}")
        if self.order_type not in VALID_ORDER_TYPES:
            raise ValueError(
                f"order_type must be one of {VALID_ORDER_TYPES}, got {self.order_type!r}"
            )
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"status must be one of {VALID_STATUSES}, got {self.status!r}"
            )
        # Coerce numeric inputs to Decimal so callers can pass str/int safely.
        if not isinstance(self.price, Decimal):
            self.price = Decimal(str(self.price))
        if not isinstance(self.quantity, Decimal):
            self.quantity = Decimal(str(self.quantity))
        if not isinstance(self.filled_qty, Decimal):
            self.filled_qty = Decimal(str(self.filled_qty))
        if self.quantity <= 0:
            raise ValueError(f"quantity must be > 0, got {self.quantity}")

    @property
    def remaining(self) -> Decimal:
        """Unfilled quantity."""
        return self.quantity - self.filled_qty

    @property
    def is_active(self) -> bool:
        """True while the order can still trade (open or partial)."""
        return self.status in ("open", "partial")

    @classmethod
    def create(
        cls,
        side: str,
        order_type: str,
        quantity: Decimal | str | int,
        price: Decimal | str | int = Decimal("0"),
        trader_id: str = "anon",
        timestamp: float | None = None,
    ) -> "Order":
        """Factory assigning a uuid4 hex id and default timestamp."""
        return cls(
            order_id=uuid.uuid4().hex,
            timestamp=_now_ms() if timestamp is None else timestamp,
            side=side,
            order_type=order_type,
            price=Decimal(str(price)),
            quantity=Decimal(str(quantity)),
            trader_id=trader_id,
        )


if __name__ == "__main__":  # pragma: no cover - demo
    o = Order.create("bid", "limit", quantity="2.5", price="100.25", trader_id="demo")
    print("Created:", o)
    o.filled_qty = Decimal("1.0")
    o.status = "partial"
    print("Remaining:", o.remaining, "| active:", o.is_active)
