"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";

import { useCreateOrgDialog } from "./useCreateOrgDialog";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** It starts the team plan that waits for the person, or isn't created. */
  forTeamPlan?: boolean;
  /** The name that plan was set up for, if any. */
  requiredName?: string | null;
}

// A form of its own for each required name, as one can come, go or change
// while the page is open.
export function CreateOrgDialog(props: Props) {
  return <CreateOrgForm key={props.requiredName ?? ""} {...props} />;
}

function CreateOrgForm({
  open,
  onOpenChange,
  forTeamPlan = false,
  requiredName,
}: Props) {
  const { form, isPending, handleNameChange, handleSubmit, handleClose } =
    useCreateOrgDialog({
      onClose: () => onOpenChange(false),
      forTeamPlan,
      requiredName: requiredName ?? "",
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
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label="Description (optional)"
                    placeholder="What is this organization for?"
                    textSize="body-lg"
                    wrapperClassName="!mb-0"
                  />
                </FormControl>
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
