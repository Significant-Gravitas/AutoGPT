"""Tests for the provider-agnostic inbox header precision classifier."""

import re
import time
from pathlib import Path

import pytest

from backend.integrations.inbox_discovery import catalog, classifier
from backend.integrations.inbox_discovery.classifier import classify_inbox_headers
from backend.integrations.inbox_discovery.models import (
    InboxMessageHeader,
    InboxScanStats,
)

_SLACK_INVOICE = InboxMessageHeader(
    from_name="Slack",
    from_email="billing@slack.com",
    subject="Your Slack invoice is ready",
)


def test_a_partial_scan_keeps_its_tools_but_leaves_its_mailbox_unfinished():
    result = classify_inbox_headers(
        [_SLACK_INVOICE],
        source="microsoft",
        user_email="dana@example.com",
        stats=InboxScanStats(queries_run=4, messages_inspected=1, partial=True),
    )

    assert [t.slug for t in result.detected_tools] == ["slack"]
    assert result.scanned_providers == ["microsoft"]
    assert not result.scanned_in_full("microsoft")


def test_a_complete_rescan_finishes_a_mailbox_a_partial_scan_left():
    partial = classify_inbox_headers(
        [_SLACK_INVOICE],
        source="microsoft",
        stats=InboxScanStats(messages_inspected=1, partial=True),
    )
    complete = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email="Linear <notifications@linear.app>",
                subject="Issue assigned to you",
            )
        ],
        source="microsoft",
        stats=InboxScanStats(messages_inspected=1),
    )

    merged = partial.merge(complete)

    assert merged.scanned_in_full("microsoft")
    assert merged.stats.partial is False
    assert {t.slug for t in merged.detected_tools} == {"slack", "linear"}
    # The newer scan decides: cut short again, the mailbox is unfinished again.
    assert not merged.merge(partial).scanned_in_full("microsoft")


def test_newsletters_whose_unsubscribe_header_is_unknown_name_no_tool():
    """Graph never reports List-Unsubscribe, so two Outlook newsletters must
    not pass for the notifications Gmail would have dropped."""
    newsletters = [
        InboxMessageHeader(
            from_name="Slack",
            from_email="team@slack.com",
            subject=subject,
            has_list_unsubscribe=None,
        )
        for subject in (
            "Tips to get more from your channels",
            "Your team's month in Slack",
        )
    ]

    result = classify_inbox_headers(
        newsletters, source="microsoft", user_email="dana@example.com"
    )

    assert result.detected_tools == []


def test_a_vendor_under_the_same_public_suffix_is_not_the_user_s_own_company(
    monkeypatch: pytest.MonkeyPatch,
):
    entry = catalog.SupportedToolEntry(
        slug="acme",
        display_name="Acme",
        domains=("acme.co.kr",),
        category="dev",
    )
    monkeypatch.setitem(catalog.SUPPORTED_BY_DOMAIN, "acme.co.kr", entry)
    header = InboxMessageHeader(
        from_name="Acme",
        from_email="billing@mail.acme.co.kr",
        subject="Your invoice is ready",
    )

    result = classify_inbox_headers(
        [header], source="google", user_email="dana@other.co.kr"
    )

    assert [t.slug for t in result.detected_tools] == ["acme"]


def test_a_limit_of_zero_names_no_tools():
    result = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_name="GitHub",
                from_email="notifications@github.com",
                subject="[acme/api] Fix the build (#7)",
            )
        ],
        source="google",
        user_email="dana@example.com",
    )

    assert result.tool_display_names(limit=1) == ["GitHub"]
    assert result.tool_display_names(limit=0) == []


def test_a_sentry_alert_from_its_mail_domain_is_detected():
    header = InboxMessageHeader(
        from_name="Sentry",
        from_email="noreply@md.getsentry.com",
        subject="Alert triggered: error rate above 5% in acme-api",
    )

    result = classify_inbox_headers(
        [header], source="google", user_email="dana@example.com"
    )

    assert [t.slug for t in result.detected_tools] == ["mcp_sentry"]


@pytest.mark.parametrize(
    "from_name, from_email, subject",
    [
        ("Slack", "billing@slack.com", "Black Friday: 40% off your Slack subscription"),
        ("GitHub", "noreply@github.com", "Introducing a new login experience"),
    ],
)
def test_a_marketing_subject_is_no_proof_whatever_billing_or_security_words_it_has(
    from_name: str, from_email: str, subject: str
):
    header = InboxMessageHeader(
        from_name=from_name,
        from_email=from_email,
        subject=subject,
        has_list_unsubscribe=True,
    )

    result = classify_inbox_headers(
        [header], source="google", user_email="dana@example.com"
    )

    assert result.detected_tools == []


@pytest.mark.parametrize(
    "subject",
    [
        "[acme/api] Update CHANGELOG for v1.2 (#412)",
        "[acme/web] Introducing dark mode",
    ],
)
def test_a_repo_marker_keeps_a_notification_whose_subject_sounds_like_marketing(
    subject: str,
):
    header = InboxMessageHeader(
        from_name="GitHub",
        from_email="notifications@github.com",
        subject=subject,
        has_list_unsubscribe=True,
    )

    result = classify_inbox_headers(
        [header], source="google", user_email="dana@example.com"
    )

    assert [t.slug for t in result.detected_tools] == ["github"]
    assert "workspace" in result.detected_tools[0].evidence


@pytest.mark.parametrize(
    "subject",
    ["New Event: Jane Doe - Intro call", "Confirmed: Weekly triage with Dana"],
)
def test_a_subject_phrase_ending_in_a_colon_is_workspace_proof(subject: str):
    header = InboxMessageHeader(
        from_name="Linear", from_email="notifications@linear.app", subject=subject
    )

    result = classify_inbox_headers(
        [header], source="google", user_email="dana@example.com"
    )

    assert [t.slug for t in result.detected_tools] == ["linear"]
    assert "workspace" in result.detected_tools[0].evidence


@pytest.mark.parametrize(
    "domain, is_noise",
    [
        ("messaging.microsoft.com", True),
        ("eu.messaging.microsoft.com", True),
        ("notmessaging.microsoft.com", False),
    ],
)
def test_microsoft_mail_system_senders_are_noise_only_on_that_domain(
    monkeypatch: pytest.MonkeyPatch, domain: str, is_noise: bool
):
    entry = catalog.SupportedToolEntry(
        slug="contoso",
        display_name="Contoso",
        domains=("microsoft.com",),
        category="dev",
    )
    monkeypatch.setitem(catalog.SUPPORTED_BY_DOMAIN, "microsoft.com", entry)
    header = InboxMessageHeader(
        from_name="Contoso",
        from_email=f"notifications@{domain}",
        subject="Your invoice is ready",
    )

    result = classify_inbox_headers(
        [header], source="microsoft", user_email="dana@example.com"
    )

    assert [t.slug for t in result.detected_tools] == ([] if is_noise else ["contoso"])


def test_subject_proof_overrides_named_sender_and_unsubscribe():
    """Billing/security proof beats named-sender + List-Unsubscribe noise."""
    headers = [
        # Real billing alert sent by a named person with List-Unsubscribe -> KEEP (high)
        InboxMessageHeader(
            from_name="Ben from PostHog",
            from_email="ben@posthog.com",
            subject="Your PostHog usage limit reached 80%",
            has_list_unsubscribe=True,
        ),
        # Product newsletter from a named sender on an unsupported tool -> DROP
        InboxMessageHeader(
            from_name="Alex from Retool",
            from_email="alex@retool.com",
            subject="What's new in Retool this month",
            has_list_unsubscribe=True,
        ),
    ]

    result = classify_inbox_headers(headers, source="google", user_email="nick@agpt.co")
    assert [t.slug for t in result.detected_tools] == ["mcp_posthog"]
    assert result.detected_tools[0].confidence == "high"
    assert "billing" in result.detected_tools[0].evidence
    assert result.unsupported_tools == []


def test_filters_via_relays_stripe_merchant_receipts_and_human_replies():
    headers = [
        # External user relay ("via Linear") -> DROP
        InboxMessageHeader(
            from_name="Sarah via Linear",
            from_email="notifications@linear.app",
            subject="Sarah invited you to Acme workspace",
        ),
        # Third-party merchant receipt via Stripe -> DROP
        InboxMessageHeader(
            from_name="Blue Bottle Coffee",
            from_email="receipts@stripe.com",
            subject="Your receipt from Blue Bottle Coffee #1234",
        ),
        # Actual Stripe platform payout -> KEEP
        InboxMessageHeader(
            from_name="Stripe",
            from_email="notifications@stripe.com",
            subject="Your Stripe payout of $4,200 is on the way",
        ),
        # 1:1 human reply with a vendor sales rep -> DROP
        InboxMessageHeader(
            from_name="Jordan Smith",
            from_email="jordan@hubspot.com",
            subject="Re: HubSpot Enterprise pricing",
        ),
        # Automated GitHub PR notification reply with List-Unsubscribe -> KEEP
        InboxMessageHeader(
            from_name="Alice",
            from_email="notifications@github.com",
            subject="Re: [Significant-Gravitas/AutoGPT] Add inbox discovery (#16759)",
            has_list_unsubscribe=True,
        ),
        # Same-org sender -> DROP
        InboxMessageHeader(
            from_name="Billing",
            from_email="billing@agpt.co",
            subject="Your invoice is ready",
        ),
        # Quarantine digest echoing a vendor subject -> DROP
        InboxMessageHeader(
            from_name="Google Workspace",
            from_email="noreply-spamdigest@google.com",
            subject="Quarantine digest: Your invoice from Figma",
        ),
    ]

    result = classify_inbox_headers(headers, source="google", user_email="nick@agpt.co")
    slugs = {t.slug for t in result.detected_tools}
    assert slugs == {"stripe", "github"}
    assert result.unsupported_tools == []


def test_a_help_desk_s_mail_to_its_customer_is_not_zendesk_usage():
    # Acme's help desk answering one of its customers: billing words would
    # make the first high-confidence Zendesk without the rule, and the second
    # is the customer's own assignment, not a Zendesk one.
    for subject in (
        "[Acme] Invoice #1042 is wrong",
        "[Acme] Re: Assignment: essay feedback",
    ):
        customer = classify_inbox_headers(
            [
                InboxMessageHeader(
                    from_name="Acme Support",
                    from_email="support@acme.zendesk.com",
                    subject=subject,
                )
            ],
            source="google",
            user_email="dana@example.com",
        )
        assert customer.detected_tools == [], subject
        assert customer.unsupported_tools == [], subject

    # Zendesk named by the sender alone, by the subject alone, or an agent's
    # assignment notice: each still counts.
    for header in (
        InboxMessageHeader(
            from_name="Zendesk Support",
            from_email="sponsored_accounts@zendesk.com",
            subject="Your invoice is ready",
        ),
        InboxMessageHeader(
            from_name="Auto-GPT",
            from_email="support@d3v-autogpt.zendesk.com",
            subject="Verify your email address for Zendesk access",
        ),
        InboxMessageHeader(
            from_name="Acme Support",
            from_email="support@acme.zendesk.com",
            subject="[Acme] Ticket #88 assigned to you",
        ),
    ):
        result = classify_inbox_headers(
            [header], source="google", user_email="dana@example.com"
        )
        assert [t.slug for t in result.detected_tools] == ["zendesk"]

    # A single assignment notice is proof on its own, even from Graph, which
    # never reports List-Unsubscribe.
    for subject in (
        "[Acme] Assignment: Printer down",
        "Ticket #88 assigned to your group",
    ):
        result = classify_inbox_headers(
            [
                InboxMessageHeader(
                    from_name="Acme Support",
                    from_email="support@acme.zendesk.com",
                    subject=subject,
                )
            ],
            source="microsoft",
            user_email="dana@example.com",
        )
        assert [t.slug for t in result.detected_tools] == ["zendesk"], subject


def test_turbotax_mail_and_a_business_s_invoice_are_not_quickbooks_usage():
    headers = [
        # A business's invoice sent through QuickBooks, under its own name
        InboxMessageHeader(
            from_name="Acme Corp",
            from_email="quickbooks@notification.intuit.com",
            subject="Invoice 1001 from Acme Corp",
        ),
        # The same, from a sender that names QuickBooks
        InboxMessageHeader(
            from_name="QuickBooks Payments",
            from_email="quickbooks@notification.intuit.com",
            subject="Payment receipt from Acme Corp",
        ),
        # ...with a colon after the document type
        InboxMessageHeader(
            from_name="QuickBooks Payments",
            from_email="quickbooks@notification.intuit.com",
            subject="Invoice: 1001 from Acme Corp",
        ),
        # ...or a number and no "from"
        InboxMessageHeader(
            from_name="QuickBooks",
            from_email="quickbooks@notification.intuit.com",
            subject="Acme Corp: Invoice 1001",
        ),
        # TurboTax shares Intuit's domain
        InboxMessageHeader(
            from_name="TurboTax",
            from_email="billing@intuit.com",
            subject="Your TurboTax invoice",
        ),
    ]
    result = classify_inbox_headers(
        headers, source="google", user_email="dana@example.com"
    )
    assert result.detected_tools == []
    assert result.unsupported_tools == []

    # QuickBooks' and Intuit's own billing mail to the user still counts,
    # whether QuickBooks is named by both, by the sender alone or by the
    # subject alone.
    for from_name, subject in (
        ("QuickBooks", "Your QuickBooks Online subscription invoice"),
        ("QuickBooks", "Your receipt from Intuit"),
        ("QuickBooks", "Your subscription renewal"),
        ("Intuit", "Your QuickBooks Online invoice"),
    ):
        own = classify_inbox_headers(
            [
                InboxMessageHeader(
                    from_name=from_name,
                    from_email="quickbooks@notification.intuit.com",
                    subject=subject,
                )
            ],
            source="google",
            user_email="dana@example.com",
        )
        assert [t.slug for t in own.detected_tools] == ["quickbooks"], subject


def test_a_quickbooks_subject_with_a_long_run_of_spaces_is_classified_quickly():
    # A document word followed by spaces and no number used to backtrack
    # quadratically: 50,000 spaces took about 15 seconds, and classification
    # runs on the event loop. It now takes milliseconds. The limit is CPU
    # time, so a CI runner that pauses the process can't fail the test.
    header = InboxMessageHeader(
        from_name="QuickBooks",
        from_email="quickbooks@notification.intuit.com",
        subject="Invoice" + " " * 50_000 + "paid",
    )

    started = time.process_time()
    result = classify_inbox_headers([header], source="google")

    assert time.process_time() - started < 2
    assert [t.slug for t in result.detected_tools] == ["quickbooks"]


@pytest.mark.parametrize(
    "sender, subjects",
    [
        # A buyer hears about a parcel, twice, and gets a code for the courier.
        (
            "Shiprocket <no-reply@shiprocket.com>",
            [
                "Your order from Acme is out for delivery",
                "Your order from Acme has been delivered",
                "Shiprocket: your one-time password for delivery is 4821",
            ],
        ),
        # A payer, and someone a payment was made to.
        (
            "Cashfree <no-reply@cashfree.com>",
            [
                "Payment received by Acme Store",
                "Payment received via Cashfree for order 123",
                "Your Cashfree payment to Acme Store",
            ],
        ),
        ("Mercury <hello@mercury.com>", ["Acme sent you a payment"]),
        # A business's invoice to its customer.
        (
            "Acme Ltd <messaging-service@post.xero.com>",
            [
                "Invoice INV-0042 from Acme Ltd for Jo",
                "Your invoice from Acme Ltd, sent with Xero",
            ],
        ),
        # Someone applying for a job, whose account there is MyGreenhouse.
        (
            "Greenhouse <no-reply@us.greenhouse.io>",
            ["Thank you for applying to Acme", "Your MyGreenhouse login code"],
        ),
        # The guest at a meeting.
        (
            "Cal.com <hello@cal.com>",
            [
                "Confirmed: Intro call between Jo and Sam",
                "New event: Cal.com demo",
                "Verify your email to book with Cal.com",
            ],
        ),
    ],
    ids=["buyer", "payer", "payee", "customer", "applicant", "guest"],
)
def test_mail_to_people_outside_a_tool_is_not_their_use_of_it(
    sender: str, subjects: list[str]
):
    result = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email=sender, subject=subject, has_list_unsubscribe=False
            )
            for subject in subjects
        ],
        source="google",
        user_email="dana@example.com",
    )

    assert result.detected_tools == []


@pytest.mark.parametrize(
    "sender, subject, slug",
    [
        (
            "no-reply@shiprocket.com",
            "Your Shiprocket invoice for May",
            "mcp_shiprocket",
        ),
        ("no-reply@cashfree.com", "Reset your Cashfree password", "mcp_cashfree"),
        ("no-reply@post.xero.com", "Verify your Xero account", "xero"),
        ("no-reply@msg91.com", "New login to your MSG91 account", "mcp_msg91"),
        ("billing@xero.com", "Your Xero subscription has been renewed", "xero"),
        ("billing@xero.com", "Your receipt from Xero", "xero"),
        ("billing@ramp.com", "Invoice from Ramp #1042", "mcp_ramp"),
        ("no-reply@recruitcrm.io", "New login to RecruitCRM", "mcp_recruit_crm"),
    ],
)
def test_a_tools_own_bill_or_sign_in_says_someone_uses_it(
    sender: str, subject: str, slug: str
):
    result = classify_inbox_headers(
        [InboxMessageHeader(from_email=sender, subject=subject)],
        source="microsoft",
        user_email="dana@example.com",
    )

    assert [(t.slug, t.confidence) for t in result.detected_tools] == [(slug, "high")]


def test_every_slug_a_classifier_rule_names_is_in_the_supported_catalog():
    # A per-tool rule is keyed on its catalog slug, so renaming the slug
    # would switch the rule off without an error.
    source = Path(classifier.__file__).read_text(encoding="utf-8")
    named = set(re.findall(r'supported\.slug == "([a-z0-9_]+)"', source))

    assert {"stripe", "zendesk", "quickbooks"} <= named
    assert named <= {entry.slug for entry in catalog.SUPPORTED_TOOL_CATALOG}


def test_detects_supported_and_unsupported_roadmap_demand_without_leaking_unknowns():
    headers = [
        # Supported native + MCP
        InboxMessageHeader(
            from_email="notifications@slack.com",
            subject="New sign-in to your Slack workspace",
        ),
        InboxMessageHeader(
            from_email="billing@openai.com",
            subject="Your OpenAI invoice for March is ready",
        ),
        # Unsupported allowlisted SaaS
        InboxMessageHeader(
            from_email="no-reply@vercel.com",
            subject="Deployment failed on production",
        ),
        InboxMessageHeader(
            from_email="no-reply@figma.com",
            subject="Alex invited you to edit Design System",
        ),
        # Unknown random company -> MUST NOT appear anywhere in output
        InboxMessageHeader(
            from_email="billing@secret-customer-corp.io",
            subject="Your invoice #9999",
        ),
        # Personal Gmail -> MUST NOT appear
        InboxMessageHeader(
            from_email="friend@gmail.com",
            subject="Your invoice from dinner",
        ),
    ]

    result = classify_inbox_headers(
        headers, source="microsoft", user_email="nick@agpt.co"
    )
    assert result.scanned_providers == ["microsoft"]
    assert {t.slug for t in result.detected_tools} == {"slack", "openai"}
    assert {u.slug for u in result.unsupported_tools} == {"vercel", "figma"}

    # Ensure zero raw PII / unknown domains appear in serialized JSON.
    serialized = result.model_dump_json()
    assert "secret-customer-corp" not in serialized
    assert "friend@gmail.com" not in serialized
    assert "nick@agpt.co" not in serialized
    assert "#9999" not in serialized


def test_single_generic_notification_promotes_only_with_proof_or_multi_hit():
    single_weak = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email="noreply@datadoghq.com",
                subject="Something happened",
                has_list_unsubscribe=False,
            )
        ],
        source="google",
    )
    # Single generic notification on unknown subject without proof -> dropped
    assert single_weak.unsupported_tools == []

    # Two distinct messages from an automated local-part -> medium confidence
    two_hits = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email="noreply@datadoghq.com",
                subject="Monitor status update",
                has_list_unsubscribe=False,
            ),
            InboxMessageHeader(
                from_email="alerts@datadoghq.com",
                subject="Service check changed",
                has_list_unsubscribe=False,
            ),
        ],
        source="google",
    )
    assert [u.slug for u in two_hits.unsupported_tools] == ["datadog"]
    assert two_hits.unsupported_tools[0].confidence == "medium"


def test_merge_combines_google_and_microsoft_and_upgrades_confidence():
    google_res = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email="notifications@linear.app",
                subject="Issue assigned to you: ENG-42",
            ),
            # Gmail always reports whether List-Unsubscribe was sent.
            InboxMessageHeader(
                from_email="noreply@slack.com",
                subject="Message activity",
                has_list_unsubscribe=False,
            ),
            InboxMessageHeader(
                from_email="alerts@slack.com",
                subject="Channel activity",
                has_list_unsubscribe=False,
            ),
        ],
        source="google",
    )
    msft_res = classify_inbox_headers(
        [
            InboxMessageHeader(
                from_email="billing@slack.com",
                subject="Your Slack invoice is ready",
            ),
            InboxMessageHeader(
                from_email="no-reply@notion.so",
                subject="Verify your email address",
            ),
        ],
        source="microsoft",
    )

    merged = google_res.merge(msft_res)
    assert merged.scanned_providers == ["google", "microsoft"]
    by_slug = {t.slug: t for t in merged.detected_tools}
    assert set(by_slug.keys()) == {"linear", "slack", "notion"}
    assert by_slug["slack"].confidence == "high"
    assert by_slug["slack"].sources == ["google", "microsoft"]
    assert "billing" in by_slug["slack"].evidence
    assert "slack" in merged.native_provider_ids()
    assert "linear" in merged.native_provider_ids()
    assert "notion" in merged.native_provider_ids()
    assert "google" not in merged.native_provider_ids()
    assert "microsoft" not in merged.native_provider_ids()
