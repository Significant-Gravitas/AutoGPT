import { Alert02Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { CompanyAboutField } from "@/components/contextual/CompanyAboutField/CompanyAboutField";
import {
  Form,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";

import type { useEditOrgDialog } from "../useEditOrgDialog";

interface Props {
  orgName: string;
  edit: ReturnType<typeof useEditOrgDialog>;
}

export function EditOrgForm({ orgName, edit }: Props) {
  const { form, isSaving, hasFailed } = edit;
  return (
    <Form form={form} onSubmit={edit.handleSubmit} spacing="stack">
      {/* Held while it saves: what is typed then would be lost. */}
      <fieldset disabled={isSaving} className="flex min-w-0 flex-col gap-5">
        <FormField
          control={form.control}
          name="name"
          render={({ field, fieldState }) => (
            <FormItem>
              <Input
                {...field}
                id="org-name"
                label="Name"
                textSize="body-lg"
                error={fieldState.error?.message}
                aria-invalid={Boolean(fieldState.error)}
                aria-describedby={
                  fieldState.error ? "org-name-error" : "org-name-note"
                }
                wrapperClassName={fieldState.error ? undefined : "!mb-0"}
              />
              {fieldState.error ? null : (
                <Text id="org-name-note" variant="small" tone="muted">
                  Shown in the organization menu, on Home and in invitations.
                </Text>
              )}
            </FormItem>
          )}
        />
        <FormField
          control={form.control}
          name="about"
          render={({ field }) => (
            <FormItem>
              <CompanyAboutField
                id="org-about"
                label={`About ${orgName}`}
                note="Otto and your experts read this in every chat here."
                value={field.value}
                onChange={field.onChange}
              />
              <FormMessage />
            </FormItem>
          )}
        />
      </fieldset>
      {hasFailed ? (
        <Text
          variant="small"
          tone="error-strong"
          role="alert"
          className="flex items-center gap-2"
        >
          <Icon icon={Alert02Icon} size={16} />
          We couldn&apos;t save that.
        </Text>
      ) : null}
      <div className="flex flex-col gap-2 pt-2 lg:flex-row-reverse">
        <Button type="submit" loading={isSaving} disabled={!edit.canSave}>
          {hasFailed ? "Try again" : "Save changes"}
        </Button>
        <Button
          type="button"
          variant="secondary"
          disabled={isSaving}
          onClick={edit.handleClose}
        >
          {edit.isDirty ? "Cancel" : "Close"}
        </Button>
      </div>
    </Form>
  );
}
