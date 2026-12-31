import { ChargesCard } from "./ChargesCard/ChargesCard";
import { WorkCard } from "./SpendCard/WorkCard";
import { useWorkCard } from "./SpendCard/useWorkCard";

interface Props {
  orgName: string;
  scrollsIntoView: boolean;
  // Off where nobody has a plan, and so no allowance.
  hasAllowance?: boolean;
}

// What the viewer's own work used, and their charges of the same days.
export function WorkAndCharges({
  orgName,
  scrollsIntoView,
  hasAllowance = true,
}: Props) {
  const card = useWorkCard(orgName);
  return (
    <>
      <WorkCard card={card} orgName={orgName} hasAllowance={hasAllowance} />
      <ChargesCard
        heading="Your charges"
        scope={{
          team: null,
          person: { id: card.viewerID, name: "", isYou: true },
        }}
        days={card.usage.isNeverUsed ? null : card.spendDays.days}
        isReady={card.usage.isReady}
        scrollsIntoView={scrollsIntoView}
        onShowEarlier={card.spendDays.showEarlier}
      />
    </>
  );
}
