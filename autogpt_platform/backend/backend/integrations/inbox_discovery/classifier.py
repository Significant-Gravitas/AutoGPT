"""Provider-agnostic precision classifier for inbox message headers.

Turns transient ``InboxMessageHeader`` items from either Gmail or Microsoft
Graph into PII-free ``DetectedTool`` and ``UnsupportedToolDemand`` entries.

Precision rules (empirically validated against real work inboxes):
- Ignore same-organization senders, personal consumer webmail domains, and
  mail-system / quarantine digests.
- Drop external relay senders (``"Alice via Linear"``), third-party Stripe
  merchant receipts, a Zendesk help desk's mail to its customers and a
  business's invoices sent through QuickBooks, so tools used by *someone
  else* are not attributed to the user. Any other tool whose vendor mails
  people outside its own accounts (``mails_outsiders``) counts only for its
  own bill ("Your Shiprocket invoice") or for account security in a subject
  that names it.
- Drop 1:1 replies/forwards unless they come from an automated local-part with
  explicit transactional proof.
- Subject proof override: billing or security proof in the subject overrides
  named-sender / ``List-Unsubscribe`` marketing penalties (e.g. a billing limit
  alert sent by ``"Ben from PostHog"`` is kept while a product newsletter from
  ``"Alex from AgentMail"`` is dropped).
- A generic notification, with no proof in its subject, counts only when the
  sender is known to send without ``List-Unsubscribe``. Microsoft Graph never
  reports that header, so an Outlook mailbox needs subject proof or a
  transactional sender.
"""

import functools
import re
from collections import defaultdict
from collections.abc import Sequence
from email.utils import parseaddr

from backend.integrations.inbox_discovery.catalog import (
    SupportedToolEntry,
    UnsupportedToolEntry,
    extract_domain,
    extract_registrable_domain,
    match_supported_domain,
    match_unsupported_domain,
)
from backend.integrations.inbox_discovery.models import (
    Confidence,
    DetectedTool,
    EvidenceKind,
    InboxDiscoveryResult,
    InboxMessageHeader,
    InboxScanStats,
    MailProvider,
    UnsupportedToolDemand,
)

# Personal webmail providers are never SaaS tool signals.
PERSONAL_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "googlemail.com",
        "outlook.com",
        "hotmail.com",
        "live.com",
        "msn.com",
        "icloud.com",
        "me.com",
        "mac.com",
        "yahoo.com",
        "ymail.com",
        "proton.me",
        "protonmail.com",
        "aol.com",
        "fastmail.com",
        "hey.com",
        "zohomail.com",
        "gmx.com",
        "mail.com",
    }
)

# Automated local-parts that strongly indicate a system/product email rather
# than a personal cold outreach or 1:1 thread.
_AUTOMATED_LOCAL_RE = re.compile(
    r"(?:^|[._+-])("
    r"no[-_.]?reply|donotreply|do[-_.]?not[-_.]?reply|notifications?|notify|"
    r"alerts?|billing|invoices?|receipts?|payments?|security|auth|verify|"
    r"account|accounts|support|system|mailer|bot|ci|digest|updates?|team|"
    r"admin|workspace|onboarding|hello|info|support|status|events?|activity|"
    r"messages?|calendar|invites?|cloud|deploy|builds?|ops"
    r")(?:$|[._+-]|\d)",
    re.IGNORECASE,
)

# Mail-system & spam-quarantine senders that wrap or echo external subjects.
_SYSTEM_NOISE_LOCAL_RE = re.compile(
    r"^(?:noreply-spamdigest|quarantine|mailer-daemon|postmaster|bounce|bounces)$",
    re.IGNORECASE,
)

_REPLY_PREFIX_RE = re.compile(r"^\s*(?:re|fwd?|aw|sv)\s*:", re.IGNORECASE)
_VIA_RELAY_RE = re.compile(r"\bvia\s+[A-Z][\w.-]+", re.IGNORECASE)
_NAMED_SENDER_RE = re.compile(
    r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:from|at)\s+\S+",
)

_BILLING_PROOF_RE = re.compile(
    r"\b("
    r"invoice|billing|subscription|payment(?:\s+(?:failed|succeeded|received|due|declined))?|"
    r"usage\s+limit|credit(?:s)?\s+(?:limit|balance|low|added|purchased)|quota|"
    r"renewal|renew(?:ed|ing)|statement|payout|plan\s+(?:upgraded|changed|canceled|cancelled)|"
    r"your\s+receipt\s+from|auto-?pay|charge\s+failed|past\s+due|trial\s+end(?:ing|ed)"
    r")\b",
    re.IGNORECASE,
)

# Security wording that reaches only someone with an account.
_ACCOUNT_SECURITY = (
    r"verif(?:y|ication)\s+(?:your\s+)?account|"
    r"2fa|two-?factor|multi-?factor|mfa|passkey|"
    r"new\s+(?:sign-?in|login|device|ssh\s+key|access\s+token|personal\s+access\s+token|api\s+key)|"
    r"password\s+(?:reset|changed)|reset\s+(?:your\s+)?password|"
    r"sign-?in\s+(?:code|attempt|link)|oauth\s+(?:app|application|token)|"
    r"login\s+(?:code|verification|alert)"
)
_ACCOUNT_PROOF_RE = re.compile(rf"\b({_ACCOUNT_SECURITY})\b", re.IGNORECASE)
# The rest can also reach a buyer taking in a parcel or a guest booking a time.
_SECURITY_PROOF_RE = re.compile(
    rf"\b({_ACCOUNT_SECURITY}|"
    r"verif(?:y|ication)\s+(?:your\s+)?(?:code|email|link)|"
    r"one-?time\s+(?:code|password|passcode)|security\s+alert|"
    r"magic\s+link|confirm\s+your\s+email"
    r")\b",
    re.IGNORECASE,
)

# A repo, an issue key or a pull request number: no marketing blast carries one.
_STRUCTURAL_WORKSPACE_RE = re.compile(
    r"\[[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\]|\[[A-Z]{2,10}-\d+\]|\(#\d+\)",
    re.IGNORECASE,
)

_WORKSPACE_PROOF_RE = re.compile(
    r"(?:\[[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\]|\[[A-Z]{2,10}-\d+\]|\(#\d+\)|\b(?:"
    r"invited\s+you|invitation\s+to\s+join|joined\s+(?:your|the)|added\s+you\s+to|"
    r"workspace|organization|pull\s+request|pr\s+#\d+|commit|deployment|deploy(?:ed|ment\s+failed)|"
    r"build\s+(?:failed|succeeded|error)|pipeline|workflow\s+(?:run|failed)|"
    r"alert\s+triggered|incident|exception|error\s+in|issue\s+(?:assigned|created|closed)|"
    r"mentioned\s+you|assigned\s+to\s+you|commented\s+on|requested\s+your\s+review|"
    r"weekly\s+(?:digest|summary|report)|daily\s+(?:digest|summary)|"
    r"webhook|api\s+limit|rate\s+limit|domain\s+verified|certificate|scheduled\s+meeting|"
    r"new\s+event:|meeting\s+(?:notes|summary|recap)|booked\s+with\s+you|confirmed:"
    # A word ends at a boundary; a phrase ending in a colon already has.
    r")(?:\b|(?<=:)))",
    re.IGNORECASE,
)

_MARKETING_SUBJECT_RE = re.compile(
    r"\b("
    r"newsletter|webinar|changelog|what'?s\s+new|introducing|announcing|"
    r"black\s+friday|cyber\s+monday|discount|\d+%\s+off|promo\s+code|"
    r"join\s+(?:us|our)|register\s+now|save\s+your\s+spot|live\s+event|"
    r"podcast|blog\s+post|case\s+study|ebook|whitepaper|product\s+update|"
    r"release\s+notes|community\s+roundup|founder\s+story|special\s+offer|"
    r"last\s+chance|don'?t\s+miss|limited\s+time|book\s+a\s+demo|quick\s+question"
    r")\b",
    re.IGNORECASE,
)

_STRIPE_RECEIPT_RE = re.compile(
    r"\b(?:your\s+receipt\s+from|receipt\s+from|invoice\s+from)\b",
    re.IGNORECASE,
)

# The notice a Zendesk agent gets for a ticket ("[Acme] Assignment: Printer
# down", "Ticket #88 assigned to you"). "Assignment:" counts only where
# Zendesk puts it, first after the account tag, so a reply about a customer's
# own assignment ("[Acme] Re: Assignment: essay feedback") does not.
_ZENDESK_AGENT_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?assignment\s*:|\bassigned\s+to\s+(?:you|your\s+group)\b",
    re.IGNORECASE,
)

# A business's own document sent through QuickBooks: one from someone ("Invoice
# 1001 from Acme Corp", "Payment receipt from Acme Corp") or one with a number
# ("Acme Corp: Invoice 1001"). Before the number, whitespace may follow the
# word and a "No."/"#" prefix, but never two optional runs in a row: those
# split a long run of spaces every possible way, and 100,000 spaces with no
# number took about a minute on the event loop.
_QUICKBOOKS_DOCUMENT_RE = re.compile(
    r"\b(?:invoice|estimate|receipt|statement)\b"
    r"(?:.{0,60}?\bfrom\b|\s*(?:(?:no\.?|#)\s*)?\d)",
    re.IGNORECASE,
)

_CONFIDENCE_RANK: dict[Confidence, int] = {"high": 2, "medium": 1}
_EVIDENCE_RANK: dict[EvidenceKind, int] = {
    "billing": 5,
    "security": 4,
    "workspace": 3,
    "transactional": 2,
    "notification": 1,
}


def _normalize_from(header: InboxMessageHeader) -> tuple[str, str]:
    """Return ``(display_name, email_address)`` cleanly."""
    name = header.from_name.strip()
    email_addr = header.from_email.strip()
    if "@" not in email_addr and ("@" in name or "<" in name):
        parsed_name, parsed_email = parseaddr(name)
        name = parsed_name.strip()
        email_addr = parsed_email.strip()
    elif "<" in email_addr:
        parsed_name, parsed_email = parseaddr(email_addr)
        if not name and parsed_name:
            name = parsed_name.strip()
        email_addr = parsed_email.strip()
    return name.strip(" \"'"), email_addr.lower().strip(" <>\"'")


def _spelling(display_name: str) -> str:
    """A pattern for the name with its words apart or run together."""
    return r"\s*".join(re.escape(word) for word in display_name.split())


@functools.cache
def _name_pattern(display_name: str) -> re.Pattern[str]:
    """Finds the tool's name as words of its own: "Recruit CRM" or
    "RecruitCRM", but not the "Greenhouse" in "MyGreenhouse", the account of
    someone applying for a job there."""
    return re.compile(rf"(?<!\w){_spelling(display_name)}(?!\w)", re.IGNORECASE)


@functools.cache
def _own_bill_pattern(display_name: str) -> re.Pattern[str]:
    """Finds what someone owes the tool itself: "Your Shiprocket invoice" or
    "Your receipt from Xero", but not "Payment received via Cashfree", which a
    payer gets, or "Invoice from Acme, sent with Harvest", which Acme's
    customer gets."""
    name = _spelling(display_name)
    return re.compile(
        rf"\byour\s+{name}\s+"
        r"(?:invoice|bill|billing|subscription|plan|trial|renewal)\b"
        rf"|\b(?:invoice|receipt)\s+from\s+{name}(?!\w)",
        re.IGNORECASE,
    )


def _classify_message(
    header: InboxMessageHeader,
    *,
    user_registrable_domain: str,
) -> tuple[SupportedToolEntry | None, UnsupportedToolEntry | None, EvidenceKind | None]:
    """Return matched catalog entry + evidence kind, or ``(None, None, None)``."""
    from_name, from_email = _normalize_from(header)
    if not from_email or "@" not in from_email:
        return None, None, None

    local_part = from_email.split("@", 1)[0]
    full_domain = extract_domain(from_email)
    reg_domain = extract_registrable_domain(full_domain)
    if not full_domain or not reg_domain:
        return None, None, None

    # Ignore internal same-company email, consumer webmail, and mail-system digests.
    if user_registrable_domain and reg_domain == user_registrable_domain:
        return None, None, None
    if reg_domain in PERSONAL_EMAIL_DOMAINS:
        return None, None, None
    if (
        _SYSTEM_NOISE_LOCAL_RE.match(local_part)
        or full_domain == "messaging.microsoft.com"
        or full_domain.endswith(".messaging.microsoft.com")
    ):
        return None, None, None

    supported = match_supported_domain(full_domain)
    unsupported = (
        None if supported is not None else match_unsupported_domain(full_domain)
    )
    if supported is None and unsupported is None:
        return None, None, None

    subject = header.subject.strip()

    # Drop external relays ("Alice via Linear") — usually someone else's workspace.
    if from_name and _VIA_RELAY_RE.search(from_name):
        return None, None, None

    # Drop third-party merchant receipts sent over Stripe's receipt infrastructure
    # ("Your receipt from Acme Coffee" with from_name="Acme Coffee").
    if supported is not None and supported.slug == "stripe":
        if _STRIPE_RECEIPT_RE.search(subject) and "stripe" not in from_name.lower():
            return None, None, None

    # Each help desk on Zendesk mails its customers from its own
    # <account>.zendesk.com address under the company's name ("Acme Support"),
    # which only says the user once asked Acme for help. Zendesk's own mail
    # ("Zendesk Support", "Verify your email address for Zendesk access") and
    # an agent's ("Sign in to Zendesk", "[Acme] Assignment: ...") name Zendesk
    # or the assignment.
    is_zendesk_assignment = bool(
        supported is not None
        and supported.slug == "zendesk"
        and _ZENDESK_AGENT_RE.search(subject)
    )
    if supported is not None and supported.slug == "zendesk":
        if not (
            "zendesk" in from_name.lower()
            or "zendesk" in subject.lower()
            or is_zendesk_assignment
        ):
            return None, None, None

    # Intuit mails TurboTax and Intuit-account users from intuit.com too, and
    # QuickBooks delivers its users' invoices to their customers under the
    # business's name. Intuit mail counts only when it names QuickBooks, and
    # a document counts only when its subject names QuickBooks or Intuit
    # ("Your receipt from Intuit"), not when a business sent it.
    if supported is not None and supported.slug == "quickbooks":
        lowered = subject.lower()
        names_quickbooks = "quickbooks" in lowered
        if reg_domain == "intuit.com" and not (
            names_quickbooks or "quickbooks" in from_name.lower()
        ):
            return None, None, None
        if _QUICKBOOKS_DOCUMENT_RE.search(subject) and not (
            names_quickbooks or "intuit" in lowered
        ):
            return None, None, None

    if supported is not None and supported.mails_outsiders:
        # A buyer is told a parcel is on its way and a payer that a payment
        # went through. Only someone with an account is billed by the tool
        # itself or signs in to it ("Verify your Xero account", which is only
        # worded as proof once the name is out of it).
        name = _name_pattern(supported.display_name)
        has_billing = bool(_own_bill_pattern(supported.display_name).search(subject))
        has_security = bool(
            name.search(subject) and _ACCOUNT_PROOF_RE.search(name.sub("", subject))
        )
        if not (has_billing or has_security):
            return None, None, None
    else:
        has_billing = bool(_BILLING_PROOF_RE.search(subject))
        has_security = bool(_SECURITY_PROOF_RE.search(subject))
    # A Zendesk assignment notice is workspace proof too: it reaches only an
    # agent, and Graph never says whether it carried List-Unsubscribe.
    has_workspace = bool(_WORKSPACE_PROOF_RE.search(subject)) or is_zendesk_assignment
    is_automated_local = bool(_AUTOMATED_LOCAL_RE.search(local_part))
    is_reply = bool(_REPLY_PREFIX_RE.match(subject))
    is_named_sender = bool(from_name and _NAMED_SENDER_RE.match(from_name))
    is_marketing_subject = bool(
        _MARKETING_SUBJECT_RE.search(subject)
    ) and not _STRUCTURAL_WORKSPACE_RE.search(subject)

    # 1:1 replies/forwards are dropped unless sent by an automated address with
    # clear transactional or workspace proof (e.g. GitHub/Linear reply threads).
    if is_reply and not (
        is_automated_local and (has_billing or has_security or has_workspace)
    ):
        return None, None, None

    # A marketing subject is a blast whatever billing or security words it
    # carries ("40% off your subscription"), so it is never proof.
    if is_marketing_subject:
        return None, None, None

    # Strong billing or security proof overrides named-sender and
    # List-Unsubscribe marketing signals (e.g. "Ben from PostHog" billing alert).
    if has_billing:
        return supported, unsupported, "billing"
    if has_security:
        return supported, unsupported, "security"

    # Reject named-sender outreach lacking strong proof.
    if is_named_sender and not has_workspace:
        return None, None, None

    if has_workspace:
        return supported, unsupported, "workspace"

    # Without explicit subject proof, require an automated sender local-part and
    # reject newsletter-like headers carrying List-Unsubscribe.
    if not is_automated_local:
        return None, None, None
    if header.has_list_unsubscribe is True:
        return None, None, None

    # Distinguish transactional local-parts from generic notifications.
    if any(
        token in local_part
        for token in ("billing", "invoice", "receipt", "security", "auth", "verify")
    ):
        return supported, unsupported, "transactional"
    # A generic notification counts only from a sender known to send without
    # List-Unsubscribe: Graph never reports the header, and a newsletter would
    # pass for one.
    if header.has_list_unsubscribe is None:
        return None, None, None
    return supported, unsupported, "notification"


def _should_emit(evidence_list: list[EvidenceKind]) -> bool:
    if any(
        ev in ("billing", "security", "workspace", "transactional")
        for ev in evidence_list
    ):
        return True
    return len(evidence_list) >= 2


def _confidence_for(evidence_list: list[EvidenceKind]) -> Confidence:
    if any(ev in ("billing", "security", "workspace") for ev in evidence_list):
        return "high"
    if "transactional" in evidence_list and len(evidence_list) >= 2:
        return "high"
    return "medium"


def classify_inbox_headers(
    headers: Sequence[InboxMessageHeader],
    *,
    source: MailProvider,
    user_email: str | None = None,
    stats: InboxScanStats | None = None,
) -> InboxDiscoveryResult:
    """Classify transient headers from a single mail provider into canonical tools."""
    user_reg_domain = extract_registrable_domain(user_email) if user_email else ""

    supported_hits: dict[str, tuple[SupportedToolEntry, list[EvidenceKind]]] = {}
    unsupported_hits: dict[str, tuple[UnsupportedToolEntry, list[EvidenceKind]]] = {}
    supported_ev: dict[str, list[EvidenceKind]] = defaultdict(list)
    unsupported_ev: dict[str, list[EvidenceKind]] = defaultdict(list)

    for header in headers:
        supported, unsupported, evidence = _classify_message(
            header, user_registrable_domain=user_reg_domain
        )
        if evidence is None:
            continue
        if supported is not None:
            supported_ev[supported.slug].append(evidence)
            supported_hits[supported.slug] = (supported, supported_ev[supported.slug])
        elif unsupported is not None:
            unsupported_ev[unsupported.slug].append(evidence)
            unsupported_hits[unsupported.slug] = (
                unsupported,
                unsupported_ev[unsupported.slug],
            )

    detected_tools: list[DetectedTool] = []
    for entry, ev_list in supported_hits.values():
        if not _should_emit(ev_list):
            continue
        unique_ev = sorted(set(ev_list), key=lambda k: -_EVIDENCE_RANK[k])
        detected_tools.append(
            DetectedTool(
                slug=entry.slug,
                display_name=entry.display_name,
                native_provider=entry.native_provider,
                mcp_name=entry.mcp_name,
                category=entry.category,
                confidence=_confidence_for(ev_list),
                evidence=unique_ev,
                sources=[source],
            )
        )

    unsupported_tools: list[UnsupportedToolDemand] = []
    for u_entry, ev_list in unsupported_hits.values():
        if not _should_emit(ev_list):
            continue
        unsupported_tools.append(
            UnsupportedToolDemand(
                slug=u_entry.slug,
                display_name=u_entry.display_name,
                category=u_entry.category,
                confidence=_confidence_for(ev_list),
                sources=[source],
            )
        )

    detected_tools.sort(
        key=lambda t: (
            -_CONFIDENCE_RANK[t.confidence],
            -max((_EVIDENCE_RANK[e] for e in t.evidence), default=0),
            t.slug,
        )
    )
    unsupported_tools.sort(key=lambda u: (-_CONFIDENCE_RANK[u.confidence], u.slug))

    scan_stats = stats or InboxScanStats(messages_inspected=len(headers))
    return InboxDiscoveryResult(
        scanned_providers=[source],
        # What a partial scan found is kept, but its mailbox is not finished.
        partial_providers=[source] if scan_stats.partial else [],
        detected_tools=detected_tools,
        unsupported_tools=unsupported_tools,
        stats=scan_stats,
    )
