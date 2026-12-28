"""What an invoice bills for, which Square keeps as an order.

https://developer.squareup.com/docs/orders-api/create-orders
"""

from decimal import Decimal

from pydantic import BaseModel, Field, field_validator, model_validator

from ._locations import SquareLocation
from ._money import to_units

# Square takes at most this many decimal places in a quantity.
_MAX_QUANTITY_DECIMALS = 5


class SquareInvoiceLineInput(BaseModel):
    name: str = Field(
        default="", description="What is billed, for a line that is not a saved item"
    )
    variation_id: str = Field(
        default="",
        description="A saved item's variation ID, from Find Square Items, in place of a name",
    )
    quantity: float = Field(
        default=1,
        gt=0,
        allow_inf_nan=False,
        description="E.g. 2, or 1.5 for hours",
    )
    unit: str = Field(
        default="", description="What one of them is, e.g. hour; not for a saved item"
    )
    unit_price: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Price for one, e.g. 75.00. For a saved item, empty uses its price",
    )
    note: str = Field(default="", description="Extra detail printed under the line")

    @field_validator("quantity")
    @classmethod
    def _few_decimals(cls, value: float) -> float:
        if _decimals(value) > _MAX_QUANTITY_DECIMALS:
            raise ValueError(
                f"A quantity can have at most {_MAX_QUANTITY_DECIMALS} decimal places."
            )
        return value

    @model_validator(mode="after")
    def _one_kind_of_line(self):
        if bool(self.name.strip()) == bool(self.variation_id.strip()):
            raise ValueError("Give each line either a name or a variation_id.")
        if self.name.strip() and self.unit_price is None:
            raise ValueError(f"Give a unit_price for {self.name.strip()!r}.")
        if self.variation_id.strip() and self.unit.strip():
            raise ValueError("A saved item already has its unit; leave unit empty.")
        return self


def order_body(
    location: SquareLocation,
    customer_id: str,
    lines: list[SquareInvoiceLineInput],
    tax_percent: float,
) -> dict[str, object]:
    order: dict[str, object] = {
        "location_id": location.id,
        "customer_id": customer_id,
        "line_items": [_line_item(line, location.currency) for line in lines],
    }
    if tax_percent:
        order["taxes"] = [
            {
                "uid": "tax",
                "name": "Tax",
                "type": "ADDITIVE",
                "percentage": _plain(tax_percent),
                "scope": "ORDER",
            }
        ]
    return order


def _line_item(line: SquareInvoiceLineInput, currency: str) -> dict[str, object]:
    item: dict[str, object] = {"quantity": _plain(line.quantity)}
    if line.unit_price is not None:
        price = to_units(Decimal(str(line.unit_price)), currency)
        item["base_price_money"] = {"amount": price, "currency": currency}
    if line.note.strip():
        item["note"] = line.note.strip()
    if line.variation_id.strip():
        # Square fills in the name, price and unit saved with the item.
        return {**item, "catalog_object_id": line.variation_id.strip()}
    item["name"] = line.name.strip()
    decimals = _decimals(line.quantity)
    # Square takes a fraction of an unsaved item only with a unit.
    if decimals or line.unit.strip():
        unit = line.unit.strip() or "unit"
        item["quantity_unit"] = {
            "measurement_unit": {"custom_unit": {"name": unit, "abbreviation": unit}},
            "precision": decimals,
        }
    return item


def _decimals(value: float) -> int:
    fraction = _plain(value).partition(".")[2]
    return len(fraction)


def _plain(value: float) -> str:
    """1.0 is "1" and 0.00001 is "0.00001", never "1e-05"."""
    text = f"{Decimal(str(value)):f}"
    return text.rstrip("0").rstrip(".") if "." in text else text
