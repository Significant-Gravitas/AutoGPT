import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  orgID: string;
}

export function TeamCount({ orgID }: Props) {
  const { data: teams } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData },
  });
  if (!teams) return null;
  return (
    <Text as="span" variant="body" tone="muted" tabular>
      {teams.length}
    </Text>
  );
}
