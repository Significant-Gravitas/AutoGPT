import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

// Teams as they could be. An id only picks its square's tint.
const EXAMPLES = [
  { id: "e", name: "Design" },
  { id: "d", name: "Sales" },
  { id: "c", name: "Platform" },
];

interface Props {
  // Anyone else isn't shown the private teams they aren't in.
  seesEveryTeam: boolean;
  // Who to ask for a team, when the reader can't make one.
  whoCanStart: string;
}

/** Under General, while it is the only team in the list. */
export function OnlyGeneral({ seesEveryTeam, whoCanStart }: Props) {
  return (
    <section className="flex flex-col items-center gap-3 rounded-lg border border-dashed border-border-strong px-6 py-8 text-center">
      <span className="flex items-center">
        {EXAMPLES.map(({ id, name }, index) => (
          <span
            key={id}
            className={cn(
              "flex rounded-md bg-canvas ring-2 ring-canvas",
              index > 0 && "-ml-1.5",
              index === 1 && "-translate-y-1",
            )}
          >
            <TeamTile teamId={id} name={name} isDefault={false} size="large" />
          </span>
        ))}
      </span>
      <div className="flex flex-col gap-1">
        <Text variant="body" weight="medium" as="h2">
          {seesEveryTeam
            ? "No other teams yet"
            : "No other teams you can join yet"}
        </Text>
        <Text variant="small" tone="secondary">
          A team gives a group its own workflows, chats and members. Everyone
          starts in General.
        </Text>
      </div>
      {whoCanStart ? (
        <Text variant="small" tone="muted">
          {whoCanStart} can start one.
        </Text>
      ) : null}
    </section>
  );
}
