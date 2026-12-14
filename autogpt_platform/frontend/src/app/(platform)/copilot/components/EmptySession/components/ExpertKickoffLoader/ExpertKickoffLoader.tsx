import { BlockGridLoader } from "@/components/molecules/BlockGridLoader/BlockGridLoader";

const KICKOFF_STEPS = [
  "Reading the role and notes you gave them",
  "Setting up their workspace",
  "Writing their first message to you",
];

interface Props {
  expertName?: string;
}

export function ExpertKickoffLoader({ expertName }: Props) {
  return (
    <div className="flex h-full flex-1 items-center justify-center">
      <BlockGridLoader
        title={
          expertName
            ? `Getting ${expertName} ready`
            : "Getting your expert ready"
        }
        steps={KICKOFF_STEPS}
      />
    </div>
  );
}
