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

import type { RegisterOAuthAppValues } from "../../../helpers";
import {
  OAuthAppAccessFields,
  OAuthAppNameFields,
} from "../../OAuthAppFields/OAuthAppFields";
import { FormError } from "../../OAuthAppFields/FormError";
import { ClientTypeChoice } from "./ClientTypeChoice";

interface Props {
  form: UseFormReturn<RegisterOAuthAppValues>;
  onSubmit: (values: RegisterOAuthAppValues) => Promise<void>;
  isPending: boolean;
}

export function RegisterOAuthAppForm({ form, onSubmit, isPending }: Props) {
  return (
    <Form form={form} onSubmit={onSubmit} spacing="stack" focusInset>
      <OAuthAppNameFields />
      <FormField
        control={form.control}
        name="isPublic"
        render={({ field }) => (
          <FormItem>
            <ClientTypeChoice value={field.value} onChange={field.onChange} />
            <FormMessage />
          </FormItem>
        )}
      />
      <FormField
        control={form.control}
        name="clientID"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <Input
                {...field}
                id={field.name}
                label="Client ID (optional)"
                placeholder="Leave blank to generate one"
                wrapperClassName="!mb-0"
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />
      <OAuthAppAccessFields />
      <FormError message={form.formState.errors.root?.server?.message} />
      <Button
        type="submit"
        variant="primary"
        size="large"
        disabled={!form.formState.isValid || isPending}
        loading={isPending}
      >
        Register app
      </Button>
    </Form>
  );
}
