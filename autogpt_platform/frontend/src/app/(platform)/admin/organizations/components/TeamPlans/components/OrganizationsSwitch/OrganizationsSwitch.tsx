"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useOrganizationsSwitch } from "./useOrganizationsSwitch";

interface Props {
  org: OrgPlanSummary;
}

export function OrganizationsSwitch({ org }: Props) {
  const toggle = useOrganizationsSwitch(org);

  return (
    <>
      <span className="inline-flex items-center gap-2">
        <Switch
          checked={toggle.isOn}
          disabled={toggle.isSaving}
          onCheckedChange={toggle.change}
          aria-label={`Organizations for ${org.name}`}
        />
        {toggle.isOn ? "On" : "Off"}
      </span>
      <Dialog
        title={`Turn organizations off for ${org.name}?`}
        styling={{ maxWidth: "440px" }}
        controlled={{
          isOpen: toggle.isConfirmOpen,
          set: toggle.setConfirmOpen,
        }}
      >
        <Dialog.Content>
          <Text variant="body" tone="secondary">
            Its members and invitees lose organization settings and the switcher
            within a minute, unless they have access of their own. It stays off
            whoever owns it, until you turn it back on. Memberships, data and
            the plan are kept.
          </Text>
          <Dialog.Footer>
            <Button
              variant="secondary"
              size="small"
              disabled={toggle.isSaving}
              onClick={() => toggle.setConfirmOpen(false)}
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              size="small"
              loading={toggle.isSaving}
              onClick={() => void toggle.turnOff()}
            >
              Turn off
            </Button>
          </Dialog.Footer>
        </Dialog.Content>
      </Dialog>
    </>
  );
}
