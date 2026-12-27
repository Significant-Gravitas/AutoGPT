"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { CompanyAboutField } from "@/components/contextual/CompanyAboutField/CompanyAboutField";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";

import { useState } from "react";
import { useCreateOrgDialog } from "./useCreateOrgDialog";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** It starts the team plan that waits for the person, or isn't created. */
  forTeamPlan?: boolean;
  /** The name that plan was set up for, if any. */
  requiredName?: string | null;
  /** What AutoGPT wrote about the company with that plan, if anything. */
  about?: string | null;
}

// A form of its own for each required name and text, as they can come, go or
// change while the page is open. A new text alone waits until the dialog is
// closed, so it never replaces what somebody is typing.
export function CreateOrgDialog(props: Props) {
  const requiredName = props.requiredName ?? "";
  const about = props.about ?? "";
  const [shown, setShown] = useState({ requiredName, about });
  if (
    shown.requiredName !== requiredName ||
    (!props.open && shown.about !== about)
  ) {
    setShown({ requiredName, about });
  }

  return (
    <CreateOrgForm key={JSON.stringify(shown)} {...props} about={shown.about} />
  );
}

function CreateOrgForm({
  open,
  onOpenChange,
  forTeamPlan = false,
  requiredName,
  about,
}: Props) {
  const {
    form,
    name,
    isPrefilled,
    isPending,
    handleNameChange,
    handleSubmit,
    handleClose,
  } = useCreateOrgDialog({
    onClose: () => onOpenChange(false),
    forTeamPlan,
    requiredName: requiredName ?? "",
    about: about ?? "",
  });

  return (
    <Dialog
      title="Create organization"
      styling={{ maxWidth: "30rem" }}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (next) {
            onOpenChange(true);
            return;
          }
          if (isPending) return;
          handleClose();
        },
      }}
    >
      <Dialog.Content>
        <Form
          form={form}
          onSubmit={handleSubmit}
          className="flex flex-col gap-4 px-1"
        >
          <FormField
            control={form.control}
            name="name"
            render={({ field }) => (
              <FormItem>
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label="Name"
                    placeholder="Acme Inc."
                    textSize="body-lg"
                    readOnly={!!requiredName}
                    hint={
                      requiredName ? "You can rename it afterwards" : undefined
                    }
                    wrapperClassName="!mb-0"
                    onChange={(e) => handleNameChange(e.target.value)}
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />

          <FormField
            control={form.control}
            name="slug"
            render={({ field }) => (
              <FormItem>
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label="URL slug"
                    placeholder="acme-inc"
                    textSize="body-lg"
                    wrapperClassName="!mb-0"
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />

          <FormField
            control={form.control}
            name="description"
            render={({ field }) => (
              <FormItem>
                <CompanyAboutField
                  id={field.name}
                  label={`About ${name.trim() || "the company"} (optional)`}
                  note={
                    isPrefilled
                      ? "AutoGPT wrote this when it set up your plan, so change what isn't right. Otto and your experts read it in every chat there."
                      : "Otto and your experts read this in every chat there."
                  }
                  value={field.value ?? ""}
                  onChange={field.onChange}
                  onBlur={field.onBlur}
                />
                <FormMessage />
              </FormItem>
            )}
          />

          <div className="flex justify-end gap-2 pt-2">
            <Button
              type="button"
              variant="secondary"
              onClick={handleClose}
              disabled={isPending}
            >
              Cancel
            </Button>
            <Button type="submit" loading={isPending}>
              Create organization
            </Button>
          </div>
        </Form>
      </Dialog.Content>
    </Dialog>
  );
}
