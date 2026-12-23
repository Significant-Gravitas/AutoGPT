import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { describeChoice } from "../helpers";

interface Props {
  choice: SetupChoice;
  isSaving: boolean;
  onUse: (organization: OrganizationOption) => void;
  onCreate: (name: string) => void;
}

export function OrganizationChoice({
  choice,
  isSaving,
  onUse,
  onCreate,
}: Props) {
  const { named } = choice;

  return (
    <Alert variant="warning">
      <AlertDescription>
        <span className="flex flex-col items-start gap-3">
          <span>{describeChoice(choice)}</span>
          <span className="flex flex-wrap gap-2">
            {choice.without_plan?.map((organization) => (
              <Button
                key={organization.id}
                type="button"
                variant="secondary"
                size="small"
                disabled={isSaving}
                onClick={() => onUse(organization)}
              >
                {`Use ${organization.name}`}
              </Button>
            ))}
            {named ? (
              <Button
                type="button"
                variant="secondary"
                size="small"
                disabled={isSaving}
                onClick={() => onCreate(named)}
              >
                {`Create ${named}`}
              </Button>
            ) : null}
          </span>
        </span>
      </AlertDescription>
    </Alert>
  );
}
