import type { RecommendedExpert } from "@/app/api/__generated__/models/recommendedExpert";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { type ConsentMoment, consentLine } from "./helpers";

const FACE_SIZE = 24;

interface Props {
  team: RecommendedExpert[];
  moment: ConsentMoment;
}

// Who joins, and when: the line that makes the plan a promise, not a hire.
export function PlanConsentLine({ team, moment }: Props) {
  const expertsLabels = useExpertsLabels();
  return (
    <div className="flex items-center gap-2.5">
      {team.length > 0 ? (
        <span aria-hidden className="flex shrink-0 -space-x-1.5">
          {team.map((expert) => (
            // The ring separates the overlapping faces; it follows the
            // avatar's own rounded-xl corner.
            <span
              key={expert.template_id}
              className="flex rounded-xl ring-2 ring-surface-muted"
            >
              <ExpertAvatar
                name={expert.name}
                avatarUrl={expert.avatar_url ?? null}
                size={FACE_SIZE}
              />
            </span>
          ))}
        </span>
      ) : null}
      <Text variant="small" as="p" tone="secondary" className="text-pretty">
        {consentLine(
          team.map((expert) => expert.name),
          moment,
          expertsLabels.joins,
        )}
      </Text>
    </div>
  );
}
