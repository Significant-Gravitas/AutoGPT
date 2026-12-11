import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

interface Props {
  details: InvitationDetailsResponse;
  onOpenOrganization: () => void;
}

export function MemberView({ details, onOpenOrganization }: Props) {
  return (
    <AuthCard title={`You're already in ${details.org_name}`}>
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center">
          You&apos;re a member of {details.org_name}, so there&apos;s nothing to
          accept.
        </Text>
        <Button className="w-full" onClick={onOpenOrganization}>
          Open {details.org_name}
        </Button>
      </div>
    </AuthCard>
  );
}
