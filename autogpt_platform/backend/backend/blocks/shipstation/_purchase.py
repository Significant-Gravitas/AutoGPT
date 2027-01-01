"""The checks before a label is bought.

https://docs.shipstation.com/create-labels#create-label-from-a-rate
"""

from ._api import ShipStationAPI
from ._labels import LabelsPage
from ._rates import RateRecord, RatesReply, quotes
from ._shipments import ShipmentRecord


async def shipment_of(api: ShipStationAPI, shipment_id: str) -> ShipmentRecord:
    return await api.get(ShipmentRecord, f"/v2/shipments/{shipment_id}")


async def refuse_a_second_label(api: ShipStationAPI, shipment_id: str) -> None:
    """ShipStation has no idempotency keys, so a shipment's own labels are what
    keeps a repeated run from buying twice. A voided label can be replaced."""
    # Read after the claim: a run that held it before may have changed the status.
    shipment = await shipment_of(api, shipment_id)
    if shipment.shipment_status in ("cancelled", "processing"):
        raise ValueError(
            f"This shipment is {shipment.shipment_status} in ShipStation. Nothing "
            "was bought."
        )
    bought = await api.get(
        LabelsPage, "/v2/labels", {"shipment_id": shipment_id, "page_size": "100"}
    )
    live = next((label for label in bought.labels if label.is_live), None)
    if live:
        raise ValueError(
            f"This shipment already has label {live.label_id}, tracking number "
            f"{live.tracking_number or 'not known yet'}. Nothing was bought. Void "
            "that label first to buy another."
        )
    if bought.pages > 1:
        raise ValueError(
            "This shipment has more labels than can be checked at once, and one of "
            "them may still be in use. Nothing was bought. Check the shipment in "
            "ShipStation."
        )
    if shipment.shipment_status == "label_purchased" and not bought.labels:
        raise ValueError(
            "ShipStation says this shipment already has a label. Nothing was bought. "
            "Check the shipment in ShipStation."
        )


async def current_price(
    api: ShipStationAPI,
    shipment_id: str,
    carrier_id: str,
    service: str,
    package: str,
) -> RateRecord:
    """Today's price, saved in ShipStation under a rate ID to buy the label by."""
    options: dict[str, object] = {
        "carrier_ids": [carrier_id],
        "service_codes": [service],
    }
    if package:
        options["package_types"] = [package]
    reply = await api.query(
        RatesReply, "/v2/rates", {"shipment_id": shipment_id, "rate_options": options}
    )
    offered = [
        rate
        for rate in reply.rate_response.rates
        if rate.usable
        and rate.rate_id
        and rate.carrier_id == carrier_id
        and rate.service_code == service
        and package in ("", rate.package_type)
    ]
    if not offered:
        why = " ".join(quotes(reply.rate_response).problems)
        raise ValueError(
            f"ShipStation has no price for {service} on this shipment, so nothing "
            f"was bought. {why or 'Compare rates to see what it offers.'}"
        )
    if len(offered) > 1:
        kinds = ", ".join(sorted({rate.package_type or "none" for rate in offered}))
        raise ValueError(
            f"{service} has a price for several package types ({kinds}). Nothing was "
            "bought. Put the one the parcel is packed in into package_type."
        )
    return offered[0]
