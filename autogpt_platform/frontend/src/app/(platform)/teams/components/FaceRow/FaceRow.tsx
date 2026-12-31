import { Text } from "@/components/atoms/Text/Text";

import { PersonInitials } from "../PersonInitials/PersonInitials";

/** Initials shown before "+{n}". */
const FACES_SHOWN = 5;

export interface Face {
  user_id: string;
  name?: string | null;
  email: string;
}

/** People as initials side by side: five at most, then how many more. */
export function FaceRow({ people }: { people: Face[] }) {
  const hidden = people.length - FACES_SHOWN;
  return (
    <span className="flex items-center gap-0.5">
      {people.slice(0, FACES_SHOWN).map((person) => (
        <PersonInitials key={person.user_id} person={person} size="small" />
      ))}
      {hidden > 0 ? (
        <span className="inline-flex h-6 min-w-6 items-center justify-center rounded-pill bg-surface-hover px-1">
          <Text as="span" variant="tiny" weight="medium" tone="secondary">
            +{hidden}
          </Text>
        </span>
      ) : null}
    </span>
  );
}
