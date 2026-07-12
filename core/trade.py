"""Trade record and a lightweight trade log."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

VALID_AGGRESSOR_SIDES = ("bid", "ask")


@dataclass
class Trade:
    """A single executed trade (one maker matched by one taker).

    Price is always the resting MAKER's price (standard exchange convention).
    """

    trade_id: str
    timestamp: float
    price: Decimal
    quantity: Decimal
    aggressor_side: str  # side of the taker
    maker_order_id: str
    taker_order_id: str

    def __post_init__(self) -> None:
        if self.aggressor_side not in VALID_AGGRESSOR_SIDES:
            raise ValueError(
                f"aggressor_side must be one of {VALID_AGGRESSOR_SIDES}, "
                f"got {self.aggressor_side!r}"
            )
        if not isinstance(self.price, Decimal):
            self.price = Decimal(str(self.price))
        if not isinstance(self.quantity, Decimal):
            self.quantity = Decimal(str(self.quantity))

    @classmethod
    def create(
        cls,
        timestamp: float,
        price: Decimal,
        quantity: Decimal,
        aggressor_side: str,
        maker_order_id: str,
        taker_order_id: str,
    ) -> "Trade":
        """Factory assigning a uuid4 hex trade id."""
        return cls(
            trade_id=uuid.uuid4().hex,
            timestamp=timestamp,
            price=price,
            quantity=quantity,
            aggressor_side=aggressor_side,
            maker_order_id=maker_order_id,
            taker_order_id=taker_order_id,
        )

    @property
    def notional(self) -> Decimal:
        """price * quantity."""
        return self.price * self.quantity


@dataclass
class TradeLog:
    """An append-only list of trades with a DataFrame export."""

    trades: list[Trade] = field(default_factory=list)

    def add(self, trade: Trade) -> None:
        self.trades.append(trade)

    def extend(self, trades: list[Trade]) -> None:
        self.trades.extend(trades)

    def __len__(self) -> int:
        return len(self.trades)

    def __iter__(self):
        return iter(self.trades)

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to a pandas DataFrame (floats for analysis)."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "trade_id": t.trade_id,
                    "timestamp": t.timestamp,
                    "price": float(t.price),
                    "quantity": float(t.quantity),
                    "aggressor_side": t.aggressor_side,
                    "maker_order_id": t.maker_order_id,
                    "taker_order_id": t.taker_order_id,
                }
                for t in self.trades
            ]
        )


if __name__ == "__main__":  # pragma: no cover - demo
    log = TradeLog()
    log.add(
        Trade.create(
            timestamp=1.0,
            price=Decimal("100"),
            quantity=Decimal("1.5"),
            aggressor_side="bid",
            maker_order_id="m1",
            taker_order_id="t1",
        )
    )
    print(f"Trades: {len(log)}; notional={log.trades[0].notional}")
    print(log.to_dataframe())
