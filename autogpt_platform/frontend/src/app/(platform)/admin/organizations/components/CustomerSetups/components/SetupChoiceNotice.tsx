import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { AccountConfirmation } from "./AccountConfirmation";
import { OrganizationChoice } from "./OrganizationChoice";

interface Props {
  choice: SetupChoice;
  isSaving: boolean;
  onConfirmAccount: (accountID: string) => void;
  onUse: (organization: OrganizationOption) => void;
  onCreate: (name: string) => void;
}

// What the admin settles before a setup is saved, one thing at a time.
export function SetupChoiceNotice({
  choice,
  isSaving,
  onConfirmAccount,
  onUse,
  onCreate,
}: Props) {
  if (choice.account) {
    return (
      <AccountConfirmation
        account={choice.account}
        isSaving={isSaving}
        onConfirm={onConfirmAccount}
      />
    );
  }
  return (
    <OrganizationChoice
      choice={choice}
      isSaving={isSaving}
      onUse={onUse}
      onCreate={onCreate}
    />
  );
}
