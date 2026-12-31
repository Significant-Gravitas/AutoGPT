"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { AskForPlan } from "./components/AskForPlan";
import { NewOrganizationForm } from "./components/NewOrganizationForm";
import { useStartOrganizationDialog } from "./useStartOrganizationDialog";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

/**
 * How somebody starts an organization. With a team plan waiting for them, they
 * see what it gives, name it and create it. Without one nothing is created:
 * they are shown how to ask AutoGPT for a plan.
 */
export function StartOrganizationDialog({ open, onOpenChange }: Props) {
  const dialog = useStartOrganizationDialog({ open, onOpenChange });
  const { view, plan } = dialog;
  const isForm = view === "ready" || view === "plain";
  const invitations = isForm ? dialog.invitations : [];

  return (
    <Dialog
      title={view ? titleFor(view, invitations.length) : undefined}
      styling={{ maxWidth: "30rem", minWidth: "auto" }}
      controlled={{
        isOpen: dialog.isOpen,
        set: (next) => {
          if (!next) dialog.handleClose();
        },
      }}
    >
      <Dialog.Content>
        {isForm ? (
          <NewOrganizationForm
            // A plan with another name or text is another form; what was typed
            // for the last one isn't kept.
            key={JSON.stringify([plan?.name, plan?.about])}
            plan={view === "ready" ? plan : null}
            isLoadingPlan={dialog.isLoadingPlan}
            invitations={invitations}
            onViewInvitation={dialog.handleViewInvitation}
            onBusyChange={dialog.handleBusyChange}
            onPlanRefused={dialog.handlePlanRefused}
            onCreated={dialog.handleCreated}
            onNotNow={dialog.handleClose}
          />
        ) : null}
        {view === "ask" ? (
          <AskForPlan
            key={dialog.typedName}
            company={dialog.typedName}
            isRefused={dialog.isRefused}
            onNotNow={dialog.handleClose}
          />
        ) : null}
        {view === "changed" ? <PlanChanged /> : null}
        {view === "unknown" ? (
          <PlanUnknown
            isChecking={dialog.isCheckingAgain}
            onCheckAgain={dialog.handleCheckAgain}
            onNotNow={dialog.handleClose}
          />
        ) : null}
      </Dialog.Content>
    </Dialog>
  );
}

function PlanChanged() {
  return (
    <>
      <Text variant="body" tone="secondary">
        Nothing was created. Reload to see what AutoGPT changed.
      </Text>
      <Dialog.Footer>
        <Button onClick={() => window.location.reload()}>Reload</Button>
      </Dialog.Footer>
    </>
  );
}

interface PlanUnknownProps {
  isChecking: boolean;
  onCheckAgain: () => void;
  onNotNow: () => void;
}

function PlanUnknown({ isChecking, onCheckAgain, onNotNow }: PlanUnknownProps) {
  return (
    <>
      <Text variant="body" tone="secondary">
        A plan may still be waiting for you. Check your connection and try
        again.
      </Text>
      <Dialog.Footer>
        <Button variant="secondary" onClick={onNotNow}>
          Not now
        </Button>
        <Button loading={isChecking} onClick={onCheckAgain}>
          Try again
        </Button>
      </Dialog.Footer>
    </>
  );
}

function titleFor(
  view: NonNullable<ReturnType<typeof useStartOrganizationDialog>["view"]>,
  invitationCount: number,
) {
  if (invitationCount === 1) return "One invitation is waiting for you";
  if (invitationCount > 1) {
    return `${invitationCount} invitations are waiting for you`;
  }
  switch (view) {
    case "ready":
      return "Your team plan is ready";
    case "plain":
      return "Create organization";
    case "ask":
      return "No team plan is set up for you yet";
    case "changed":
      return "Your team plan changed";
    case "unknown":
      return "We couldn't check your team plan";
  }
}
