import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { RENEW_PLAN_URL } from "@/services/org-team/plan-status";
import type { BannerAction } from "../../helpers";

interface Props {
  action: BannerAction;
  // The banner shows Renew as a button beside its words; a compact notice
  // keeps it a link inside its sentence.
  renewAs?: "button" | "link";
}

// How a plan notice asks for a renewal, the same in the banner and in the
// builder: "Contact us to renew." with the warning before the end date, and
// Renew for those who can renew once it has passed. Both email sales.
export function PlanRenewalAction({ action, renewAs = "link" }: Props) {
  if (action === "contact") {
    return (
      <>
        {" "}
        <Link href={RENEW_PLAN_URL} variant="secondary">
          Contact us
        </Link>{" "}
        to renew.
      </>
    );
  }
  if (renewAs === "button") {
    return (
      <Button
        as="NextLink"
        href={RENEW_PLAN_URL}
        variant="primary"
        size="small"
      >
        Renew
      </Button>
    );
  }
  return (
    <>
      {" "}
      <Link href={RENEW_PLAN_URL} variant="secondary">
        Renew
      </Link>
    </>
  );
}
