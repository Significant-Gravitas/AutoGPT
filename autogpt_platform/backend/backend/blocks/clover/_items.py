"""What a business sells, as Clover's API sends it.

https://docs.clover.com/dev/reference/inventorygetitem
"""

from pydantic import BaseModel, Field

from ._api import Record, StoredRecord
from ._money import show


class CloverItem(BaseModel):
    id: str = Field(description="Item ID, which Set Clover Item Stock takes")
    name: str = ""
    sku: str = ""
    product_code: str = Field(default="", description="E.g. the barcode number")
    price: str = Field(
        default="", description="Empty when the price is typed in at each sale"
    )
    currency: str = ""
    unit: str = Field(
        default="", description="What the price is for when sold by e.g. the pound"
    )
    stock: float | None = Field(
        default=None,
        description="How many are left. Empty when Clover keeps no count for it; "
        "below zero when more were sold than counted",
    )
    low_stock_level: float | None = Field(
        default=None, description="The count at which Clover warns, if one is set"
    )
    available: bool = Field(default=True, description="Whether it can be sold now")
    stops_at_zero: bool = Field(
        default=False,
        description="Whether Clover takes it off sale by itself when it runs out",
    )
    hidden: bool = Field(default=False, description="Not shown on the register")


class StockRecord(Record):
    # stockCount, beside it, is rounded to a whole number.
    quantity: float | None = Field(default=None, allow_inf_nan=False)
    stock_alert_threshold: float | None = Field(default=None, allow_inf_nan=False)


class ItemRecord(StoredRecord):
    name: str | None = None
    sku: str | None = None
    code: str | None = None
    price: int | None = None
    price_type: str | None = None
    unit_name: str | None = None
    available: bool | None = None
    auto_manage: bool | None = None
    hidden: bool | None = None
    item_stock: StockRecord | None = None

    def has(self, words: list[str]) -> bool:
        text = f"{self.name or ''} {self.sku or ''} {self.code or ''}".casefold()
        return all(word in text for word in words)

    def has_plenty(self) -> bool:
        """Whether its count is known to be above its own low-stock level."""
        stock = self.item_stock or StockRecord()
        level = stock.stock_alert_threshold
        return (
            level is not None and stock.quantity is not None and stock.quantity > level
        )

    def shown(self, currency: str) -> CloverItem:
        stock = self.item_stock or StockRecord()
        priced = self.price is not None and self.price_type != "VARIABLE"
        return CloverItem(
            id=self.id,
            name=self.name or "",
            sku=self.sku or "",
            product_code=self.code or "",
            price=show(self.price or 0, currency) if priced else "",
            currency=currency if priced else "",
            unit=(self.unit_name or "") if self.price_type == "PER_UNIT" else "",
            stock=stock.quantity,
            low_stock_level=stock.stock_alert_threshold,
            available=self.available is not False,
            stops_at_zero=bool(self.auto_manage),
            hidden=bool(self.hidden),
        )
