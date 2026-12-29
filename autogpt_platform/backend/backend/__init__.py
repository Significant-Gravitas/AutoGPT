from backend.util.deferred_stripe import defer_stripe
from backend.util.vendor_optional_deps import skip_neo4j_optional_deps
from backend.util.vendor_telemetry import disable_vendor_telemetry

disable_vendor_telemetry()
skip_neo4j_optional_deps()
defer_stripe()
