from typing import Any

import pytest

from backend.blocks.housecall_pro._fake_housecall_test import (
    ADD_LEAD,
    ADDRESS,
    COMPANY,
    CUSTOMER,
    ESTIMATES,
    INVOICES,
    SCHEDULE,
    fake_housecall_pro,
    listing,
    reply,
    run,
)
from backend.blocks.housecall_pro.estimates import HousecallProListEstimatesBlock
from backend.blocks.housecall_pro.invoices import HousecallProListInvoicesBlock
from backend.blocks.housecall_pro.leads import HousecallProCreateLeadBlock
from backend.util.exceptions import BlockExecutionError

LIST_ESTIMATES = HousecallProListEstimatesBlock()
LIST_INVOICES = HousecallProListInvoicesBlock()
CREATE_LEAD = HousecallProCreateLeadBlock()
ESTIMATE = {
    "id": "csr_1",
    "estimate_number": "208",
    "work_status": "scheduled",
    "customer": CUSTOMER,
    "address": ADDRESS,
    "schedule": SCHEDULE,
    "assigned_employees": [],
    "options": [
        {"name": "Tank", "total_amount": 120000, "approval_status": "declined"},
        {"name": "Tankless", "total_amount": 240050, "approval_status": None},
    ],
}
INVOICE = {
    "id": "invoice_1",
    "status": "open",
    "invoice_number": "1042",
    "job_id": "job_1",
    "amount": 18005,
    "due_amount": 5,
    "due_at": "2026-04-22T16:00:00Z",
    "paid_at": None,
    "sent_at": None,
    "invoice_date": "2026-03-23T16:00:00Z",
}


async def test_an_estimate_shows_each_options_price_and_approval():
    with fake_housecall_pro() as fake:
        fake.on(ESTIMATES, listing("estimates", ESTIMATE))
        found = await run(LIST_ESTIMATES)
    (estimate,) = found["estimates"]
    assert estimate["number"] == "208"
    assert estimate["customer"] == "Sam Patel"
    assert estimate["schedule"]["start"] == "2026-03-23T09:00:00-05:00"
    assert estimate["options"] == [
        {"name": "Tank", "total": "1200.00", "approval": "declined"},
        {"name": "Tankless", "total": "2400.50", "approval": ""},
    ]


async def test_estimates_are_limited_to_what_was_asked_for():
    with fake_housecall_pro() as fake:
        fake.on(ESTIMATES, listing("estimates"))
        await run(
            LIST_ESTIMATES,
            customer_id="cus_1",
            status=["completed"],
            end_date="2026-03-08",
            page=2,
        )
    params = fake.params(ESTIMATES)
    assert params["customer_id"] == "cus_1"
    assert params["work_status[]"] == ["completed"]
    assert params["scheduled_start_max"] == "2026-03-09T04:59:59Z"
    assert params["page"] == "2"
    assert "scheduled_start_min" not in params


async def test_an_invoice_shows_what_is_still_owed():
    with fake_housecall_pro() as fake:
        fake.on(INVOICES, listing("invoices", INVOICE, {"id": "invoice_2"}))
        found = await run(LIST_INVOICES)
    open_invoice, bare = found["invoices"]
    assert (open_invoice["total"], open_invoice["owed"]) == ("180.05", "0.05")
    assert (open_invoice["job_id"], open_invoice["paid_at"]) == ("job_1", "")
    assert (bare["total"], bare["owed"]) == (None, None)
    assert fake.sent(COMPANY) == []


@pytest.mark.parametrize("date_type", ["created", "due", "paid"])
async def test_the_days_apply_to_the_date_that_was_picked(date_type: str):
    with fake_housecall_pro() as fake:
        fake.on(INVOICES, listing("invoices"))
        await run(
            LIST_INVOICES,
            status=["open", "pending_payment"],
            customer_id="cus_1",
            start_date="2026-06-01",
            end_date="2026-06-30",
            date_type=date_type,
        )
    params = fake.params(INVOICES)
    assert params["status[]"] == ["open", "pending_payment"]
    assert params["customer_uuid[]"] == ["cus_1"]
    assert {key: value for key, value in params.items() if "_at_" in key} == {
        f"{date_type}_at_min": "2026-06-01T05:00:00Z",
        f"{date_type}_at_max": "2026-07-01T04:59:59Z",
    }


async def test_invoice_days_out_of_order_are_refused():
    with fake_housecall_pro() as fake:
        with pytest.raises(BlockExecutionError, match="before the start"):
            await run(LIST_INVOICES, start_date="2026-06-02", end_date="2026-06-01")
    assert fake.calls == []


@pytest.mark.parametrize(
    "optional",
    [{}, {"address_id": "adr_1", "lead_source": "Website"}],
    ids=["bare", "full"],
)
async def test_a_lead_is_added_for_the_customer(optional: dict[str, Any]):
    lead = {"id": "lea_1", "number": 77, "status": "open", "customer": CUSTOMER}
    with fake_housecall_pro() as fake:
        fake.on(ADD_LEAD, reply(lead, 201))
        made = await run(
            CREATE_LEAD, customer_id="cus_1", note=" New furnace ", **optional
        )
    assert fake.body(ADD_LEAD) == {
        "customer_id": "cus_1",
        "note": "New furnace",
        **optional,
    }
    assert made["lead_id"] == "lea_1"
    assert (made["lead"]["number"], made["lead"]["customer"]) == ("77", "Sam Patel")


async def test_a_refused_lead_passes_on_the_reason():
    with fake_housecall_pro() as fake:
        fake.on(ADD_LEAD, reply({"error": {"message": "Customer not found"}}, 422))
        with pytest.raises(BlockExecutionError, match="Customer not found"):
            await run(CREATE_LEAD, customer_id="cus_9", note="New furnace")
