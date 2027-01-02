import { useEffect, useRef } from "react";
import { Controller } from "react-hook-form";

import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { CompanyAboutField } from "@/components/contextual/CompanyAboutField/CompanyAboutField";

import type { useNewOrganization } from "../useNewOrganization";

interface Props {
  organization: ReturnType<typeof useNewOrganization>;
  /** Beside the name's label. */
  hint?: string;
}

/** The organization's name, and what the company does. */
export function OrganizationFields({ organization, hint }: Props) {
  const { form, name, lockedName, isPrefilled, isCreating } = organization;
  const { errors } = form.formState;
  return (
    <>
      {lockedName ? (
        <LockedName name={lockedName} error={errors.name?.message} />
      ) : (
        <div className="flex flex-col gap-1">
          <Controller
            control={form.control}
            name="name"
            render={({ field }) => (
              <Input
                {...field}
                id="organization-name"
                label="Organization name"
                placeholder="Acme Inc."
                textSize="body-lg"
                autoComplete="organization"
                hint={hint}
                required
                disabled={isCreating}
                aria-invalid={Boolean(errors.name)}
                aria-describedby="organization-name-error"
                wrapperClassName="!mb-0"
              />
            )}
          />
          <FieldError id="organization-name-error">
            {errors.name?.message}
          </FieldError>
        </div>
      )}
      <div className="flex flex-col gap-1">
        <Controller
          control={form.control}
          name="about"
          render={({ field }) => (
            <CompanyAboutField
              id="organization-about"
              label={`About ${name || "the company"} (optional)`}
              note={
                isPrefilled
                  ? "AutoGPT wrote this when it set up your plan, so change what isn't right. Otto and your experts read it in every chat there."
                  : "Otto and your experts read this in every chat there."
              }
              disabled={isCreating}
              errorID={errors.about ? "organization-about-error" : undefined}
              value={field.value}
              onChange={field.onChange}
            />
          )}
        />
        <FieldError id="organization-about-error">
          {errors.about?.message}
        </FieldError>
      </div>
    </>
  );
}

function LockedName({ name, error }: { name: string; error?: string }) {
  return (
    <div className="flex flex-col gap-2">
      <Text variant="large" weight="medium" as="span">
        Organization name
      </Text>
      <div className="flex min-h-[2.875rem] w-full items-center rounded-xl border border-border-base bg-surface-hover px-4 py-2">
        <Text variant="body" as="span" tone="primary" className="break-words">
          {name}
        </Text>
      </div>
      <Text variant="small" tone="muted">
        AutoGPT set this name. You can rename it afterwards.
      </Text>
      <FieldError>{error}</FieldError>
    </div>
  );
}

// In the flow, not over what follows, so a long sentence can wrap. The button
// stays in view below a long form, so what it says may be out of view, or
// behind that button: the margin is the button's height.
function FieldError({ id, children }: { id?: string; children?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (children) ref.current?.scrollIntoView({ block: "nearest" });
  }, [children]);

  return (
    <div ref={ref} id={id} role="alert" className="scroll-my-28 empty:hidden">
      {children ? (
        <Text variant="small" weight="medium" tone="error">
          {children}
        </Text>
      ) : null}
    </div>
  );
}
