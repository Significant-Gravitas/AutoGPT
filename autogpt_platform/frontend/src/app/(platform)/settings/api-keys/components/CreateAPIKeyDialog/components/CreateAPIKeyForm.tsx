"use client";

import type { UseFormReturn } from "react-hook-form";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";

import { PermissionsCheckboxGroup } from "@/components/molecules/PermissionsCheckboxGroup/PermissionsCheckboxGroup";

import { PERMISSION_GROUPS, type CreateAPIKeyFormValues } from "../schema";
import { TeamField } from "@/components/contextual/TeamPicker/TeamField";
import type { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";

interface Props {
  form: UseFormReturn<CreateAPIKeyFormValues>;
  onSubmit: (values: CreateAPIKeyFormValues) => Promise<void> | void;
  isPending: boolean;
  teamSelection: ReturnType<typeof useCreateTeamSelection>;
}

export function CreateAPIKeyForm({
  form,
  onSubmit,
  isPending,
  teamSelection,
}: Props) {
  return (
    <Form form={form} onSubmit={onSubmit} spacing="stack" focusInset>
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
                placeholder="My integration key"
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
                placeholder="Describe what this key is used for"
                wrapperClassName="!mb-0"
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />

      <TeamField
        label="This key works in"
        selection={teamSelection}
        organizationDetail={(organization) =>
          `Anything you can do at ${organization}.`
        }
        teamHint={(team, organization) =>
          `Only what you can do in ${team}. Nothing else at ${organization}.`
        }
      />

      <FormField
        control={form.control}
        name="permissions"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <PermissionsCheckboxGroup
                label="Permissions"
                description="A key can only do what your own account is allowed to do in this organization. Ticking a permission never adds access you don’t already have."
                idPrefix="api-key"
                groups={PERMISSION_GROUPS}
                value={field.value}
                onChange={field.onChange}
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />

      <Button
        type="submit"
        variant="primary"
        size="large"
        disabled={
          !form.formState.isValid || isPending || !teamSelection.isReady
        }
        loading={isPending}
      >
        Create key
      </Button>
    </Form>
  );
}
