import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { OrganizationButtons } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/OrganizationButtons";
import { SwitchToList } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/SwitchToList";
import {
  type Person,
  settingsLabel,
} from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import { useOrganizationFacts } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationFacts";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { Org } from "@/services/org-team/store";

interface Props {
  title: string;
  /** The open organization, if the person is in one. */
  organization: Org | null;
  isOwnPlace: boolean;
  person: Person;
  isOpen: boolean;
  onOpenChange: (isOpen: boolean) => void;
}

export function PlaceSheet({
  title,
  organization,
  isOwnPlace,
  person,
  isOpen,
  onOpenChange,
}: Props) {
  return (
    <Dialog
      title={title}
      variant="compact"
      className="max-h-[85vh]"
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        {organization ? <OrganizationTop org={organization} /> : null}
        {isOwnPlace ? (
          <Text variant="small" tone="secondary" className="mb-3">
            Just you
          </Text>
        ) : null}
        <div className="h-px bg-separator" />
        <SwitchToList person={person} onSwitch={() => onOpenChange(false)} />
      </Dialog.Content>
    </Dialog>
  );
}

function OrganizationTop({ org }: { org: Org }) {
  const facts = useOrganizationFacts(org);
  return (
    <div className="flex flex-col gap-3 pb-3">
      {facts.isPlanLoading || facts.isRoleLoading ? (
        <Skeleton className="my-1 h-3 w-56" />
      ) : (
        <Text variant="small" tone="secondary">
          {facts.sheetLine}
        </Text>
      )}
      <OrganizationButtons facts={facts}>
        {settingsLabel(org.name)}
      </OrganizationButtons>
    </div>
  );
}
