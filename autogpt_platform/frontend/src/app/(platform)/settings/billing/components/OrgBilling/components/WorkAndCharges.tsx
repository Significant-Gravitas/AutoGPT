import { ChargesCard } from "./ChargesCard/ChargesCard";
import { WorkCard } from "./SpendCard/WorkCard";
import { useWorkCard } from "./SpendCard/useWorkCard";

interface Props {
  orgName: string;
  scrollsIntoView: boolean;
  // False where payments are off: nobody has a plan or an allowance, and nobody
  // pays.
  hasPlans?: boolean;
}

// What the viewer's own work used, and their charges of the same days.
export function WorkAndCharges({
  orgName,
  scrollsIntoView,
  hasPlans = true,
}: Props) {
  const card = useWorkCard(orgName);
  return (
    <>
      <WorkCard card={card} orgName={orgName} hasPlans={hasPlans} />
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
