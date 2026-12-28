import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { CompanyAboutField } from "@/components/contextual/CompanyAboutField/CompanyAboutField";
import {
  getAmountError,
  REFERENCE_MAX_LENGTH,
} from "../../../TeamPlans/components/AddCreditsDialog/helpers";
import {
  getEndDateError,
  getSeatsError,
  MAX_SEATS,
  NOTE_MAX_LENGTH,
  TIER_OPTIONS,
  toTier,
} from "../../../TeamPlans/components/SetPlanDialog/helpers";
import {
  getCreditsProblem,
  getReferenceProblem,
  ORGANIZATION_NAME_MAX_LENGTH,
  type SetupForm,
  toPlanForm,
} from "../../helpers";

interface Props {
  idPrefix: string;
  form: SetupForm;
  onChange: (patch: Partial<SetupForm>) => void;
  disabled?: boolean;
}

export function CustomerSetupFields({
  idPrefix,
  form,
  onChange,
  disabled,
}: Props) {
  const plan = toPlanForm(form);

  return (
    <fieldset
      disabled={disabled}
      className="grid min-w-0 grid-cols-1 gap-x-4 gap-y-3 md:grid-cols-2"
    >
      <Select
        id={`${idPrefix}-tier`}
        label="Tier"
        placeholder="Choose a tier"
        size="small"
        value={form.tier}
        onValueChange={(value) => onChange({ tier: toTier(value) })}
        options={TIER_OPTIONS}
        disabled={disabled}
        wrapperClassName="!mb-0"
      />
      <Input
        id={`${idPrefix}-seats`}
        label="Seats"
        type="number"
        size="small"
        min={1}
        max={MAX_SEATS}
        step={1}
        hint="The buyer takes one"
        value={form.seats}
        onChange={(event) => onChange({ seats: event.target.value })}
        error={getSeatsError(plan)}
        wrapperClassName="!mb-0"
      />
      <Input
        id={`${idPrefix}-credits`}
        label="Credits"
        type="amount"
        decimalCount={0}
        size="small"
        hint="Optional, 100 = $1"
        placeholder="50,000"
        value={form.credits}
        onChange={(event) => onChange({ credits: event.target.value })}
        error={getAmountError(form.credits)}
        wrapperClassName="!mb-0"
      />
      <Input
        id={`${idPrefix}-reference`}
        label="Payment reference"
        size="small"
        autoComplete="off"
        spellCheck={false}
        maxLength={REFERENCE_MAX_LENGTH}
        hint="With credits"
        placeholder="INV-1042"
        value={form.reference}
        onChange={(event) => onChange({ reference: event.target.value })}
        error={getCreditsProblem(form) ?? getReferenceProblem(form)}
        wrapperClassName="!mb-0"
      />
      {form.organization ? (
        <div className="flex min-w-0 items-end gap-2">
          <Input
            id={`${idPrefix}-organization`}
            label="Their organization"
            size="small"
            readOnly
            value={form.organization.name}
            wrapperClassName="!mb-0 min-w-0 flex-1"
          />
          <Button
            type="button"
            variant="secondary"
            size="small"
            className="shrink-0"
            onClick={() => onChange({ organization: null })}
          >
            Choose again
          </Button>
        </div>
      ) : (
        <Input
          id={`${idPrefix}-organization`}
          label="Organization name"
          size="small"
          autoComplete="off"
          maxLength={ORGANIZATION_NAME_MAX_LENGTH}
          hint="Optional"
          placeholder="Leave empty to let them name it"
          value={form.organizationName}
          onChange={(event) =>
            onChange({ organizationName: event.target.value })
          }
          wrapperClassName="!mb-0"
        />
      )}
      <div className="flex min-w-0 items-end gap-2">
        <Input
          id={`${idPrefix}-end-date`}
          label="Last day"
          type="date"
          size="small"
          hint="Optional"
          value={form.endDate}
          onChange={(event) => onChange({ endDate: event.target.value })}
          error={getEndDateError(plan)}
          wrapperClassName="!mb-0 min-w-0 flex-1"
        />
        {form.endDate ? (
          <Button
            type="button"
            variant="secondary"
            size="small"
            aria-label="Clear last day"
            withTooltip={false}
            className="shrink-0"
            onClick={() => onChange({ endDate: "" })}
          >
            Clear
          </Button>
        ) : null}
      </div>
      <div className="md:col-span-2">
        <CompanyAboutField
          id={`${idPrefix}-about`}
          label="About the company"
          note="Optional. The customer reads this and can change it. Otto and their experts read it in every chat there."
          size="small"
          value={form.about}
          onChange={(about) => onChange({ about })}
        />
      </div>
      <div className="md:col-span-2">
        <Input
          id={`${idPrefix}-note`}
          label="Internal note"
          size="small"
          hint="Optional. No names or email addresses: it is kept with the plan"
          maxLength={NOTE_MAX_LENGTH}
          placeholder="Annual plan"
          value={form.note}
          onChange={(event) => onChange({ note: event.target.value })}
          wrapperClassName="!mb-0"
        />
      </div>
    </fieldset>
  );
}
