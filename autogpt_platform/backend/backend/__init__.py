from backend.util.deferred_stripe import defer_stripe
from backend.util.vendor_telemetry import disable_vendor_telemetry

disable_vendor_telemetry()
defer_stripe()
