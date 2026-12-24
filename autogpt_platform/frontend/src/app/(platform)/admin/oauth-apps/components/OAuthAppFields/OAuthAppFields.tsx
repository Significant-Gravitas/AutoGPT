"use client";

import { useFormContext } from "react-hook-form";

import { Input } from "@/components/atoms/Input/Input";
import {
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";
import { PermissionsCheckboxGroup } from "@/components/molecules/PermissionsCheckboxGroup/PermissionsCheckboxGroup";

import { OAUTH_SCOPE_GROUPS, type OAuthAppFieldValues } from "../../helpers";

export function OAuthAppNameFields() {
  const { control } = useFormContext<OAuthAppFieldValues>();

  return (
    <>
      <FormField
        control={control}
        name="name"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <Input
                {...field}
                id={field.name}
                label="Name"
                placeholder="My integration"
                wrapperClassName="!mb-0"
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />
      <FormField
        control={control}
        name="description"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <Input
                {...field}
                id={field.name}
                label="Description (optional)"
                placeholder="What the app is and who runs it"
                wrapperClassName="!mb-0"
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />
    </>
  );
}

export function OAuthAppAccessFields() {
  const { control } = useFormContext<OAuthAppFieldValues>();

  return (
    <>
      <FormField
        control={control}
        name="redirectURIs"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <Input
                {...field}
                id={field.name}
                type="textarea"
                rows={4}
                label="Redirect URIs, one per line"
                placeholder="https://example.com/oauth/callback"
                hint="HTTPS, or HTTP on localhost or a loopback IP."
                wrapperClassName="!mb-0"
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />
      <FormField
        control={control}
        name="scopes"
        render={({ field }) => (
          <FormItem>
            <FormControl>
              <PermissionsCheckboxGroup
                label="Scopes"
                idPrefix="oauth-app"
                groups={OAUTH_SCOPE_GROUPS}
                value={field.value}
                onChange={field.onChange}
              />
            </FormControl>
            <FormMessage />
          </FormItem>
        )}
      />
    </>
  );
}
