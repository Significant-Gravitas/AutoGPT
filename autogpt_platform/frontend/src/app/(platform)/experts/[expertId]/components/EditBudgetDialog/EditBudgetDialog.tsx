"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  type BudgetedExpert,
  type BudgetTeam,
  useEditBudgetDialog,
} from "./useEditBudgetDialog";

interface Props {
  expert: BudgetedExpert;
  team?: BudgetTeam;
  /** Under the weekly limit: what is spent of it, or who shares it. */
  note: string;
  /** Under the field for the approval, which only a team's expert has. */
  approvalNote?: string;
  open: boolean;
  onClose: () => void;
}

// It stands under the box, over whatever follows, so that makes room for it.
const AMOUNT_ERROR = "Enter a dollar amount like 25 or 12.50";

export function EditBudgetDialog({
  expert,
  team,
  note,
  approvalNote,
  open,
  onClose,
}: Props) {
  const {
    value,
    setValue,
    dailyValue,
    setDailyValue,
    fiveHourValue,
    setFiveHourValue,
    approvalValue,
    setApprovalValue,
    weeklyInvalid,
    dailyInvalid,
    fiveHourInvalid,
    approvalInvalid,
    fiveHourEndsAt,
    isInvalid,
    isPending,
    save,
  } = useEditBudgetDialog({ expert, team, open, onClose });

  return (
    <Dialog
      variant="compact"
      title="Budget limits"
      styling={{ maxWidth: "24rem" }}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next) onClose();
        },
      }}
    >
      <Dialog.Content>
        <form onSubmit={save} className="flex flex-col gap-4 px-1">
          <div className="flex flex-col gap-1.5">
            <Input
              id="expert-weekly-budget"
              size="small"
              label="Weekly budget"
              labelVariant="small"
              placeholder="e.g. 25"
              value={value}
              error={weeklyInvalid ? AMOUNT_ERROR : undefined}
              onChange={(event) => setValue(event.target.value)}
              wrapperClassName={weeklyInvalid ? "!mb-4" : "!mb-0"}
            />
            <Text variant="small" tone="muted">
              What {expert.name} may spend each week, in dollars. Leave empty
              for the default, or enter 0 to remove the cap.
            </Text>
            <Text variant="small" tone="muted">
              {note}
            </Text>
          </div>
          <div className="flex flex-col gap-1.5">
            <Input
              id="expert-daily-budget"
              size="small"
              label="Daily limit (optional)"
              labelVariant="small"
              placeholder="No limit"
              value={dailyValue}
              error={dailyInvalid ? AMOUNT_ERROR : undefined}
              onChange={(event) => setDailyValue(event.target.value)}
              wrapperClassName={dailyInvalid ? "!mb-4" : "!mb-0"}
            />
            <Text variant="small" tone="muted">
              Once it&apos;s used up, new runs are skipped until midnight UTC.
              Leave empty for no limit.
            </Text>
          </div>
          <div className="flex flex-col gap-1.5">
            <Input
              id="expert-five-hour-budget"
              size="small"
              label="5-hour limit (optional)"
              labelVariant="small"
              placeholder="No limit"
              value={fiveHourValue}
              error={fiveHourInvalid ? AMOUNT_ERROR : undefined}
              onChange={(event) => setFiveHourValue(event.target.value)}
              wrapperClassName={fiveHourInvalid ? "!mb-4" : "!mb-0"}
            />
            <Text variant="small" tone="muted">
              Once it&apos;s used up, new runs are skipped until the 5-hour
              window ends
              {fiveHourEndsAt ? `; this one ends at ${fiveHourEndsAt}` : ""}.
              Leave empty for no limit.
            </Text>
          </div>
          {approvalNote ? (
            <div className="flex flex-col gap-1.5">
              <Input
                id="expert-approval-threshold"
                size="small"
                label="Approval needed past (optional)"
                labelVariant="small"
                placeholder="e.g. 10"
                value={approvalValue}
                error={approvalInvalid ? AMOUNT_ERROR : undefined}
                onChange={(event) => setApprovalValue(event.target.value)}
                wrapperClassName={approvalInvalid ? "!mb-4" : "!mb-0"}
              />
              <Text variant="small" tone="muted">
                {approvalNote}
              </Text>
            </div>
          ) : null}
          <div className="flex justify-end gap-2">
            <Button
              size="small"
              type="button"
              variant="secondary"
              onClick={onClose}
            >
              Cancel
            </Button>
            <Button
              size="small"
              type="submit"
              variant="primary"
              disabled={isInvalid}
              loading={isPending}
            >
              Save budget
            </Button>
          </div>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
