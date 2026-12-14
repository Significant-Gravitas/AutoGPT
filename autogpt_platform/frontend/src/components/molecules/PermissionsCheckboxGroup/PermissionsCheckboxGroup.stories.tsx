import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";

import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import { buildPermissionGroups, SCOPE_GROUPS } from "@/lib/api-key-scopes";

import { PermissionsCheckboxGroup } from "./PermissionsCheckboxGroup";

const meta: Meta<typeof PermissionsCheckboxGroup> = {
  title: "Molecules/PermissionsCheckboxGroup",
  tags: ["autodocs"],
  component: PermissionsCheckboxGroup,
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "A labelled list of permissions to tick, grouped by the API version that checks them. Used by the API key form and the admin OAuth app form.",
      },
    },
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const Default: Story = {
  render: function DefaultStory() {
    const [value, setValue] = useState<APIKeyPermission[]>(["READ_GRAPH"]);

    return (
      <div className="w-[28rem]">
        <PermissionsCheckboxGroup
          label="Permissions"
          idPrefix="story"
          groups={buildPermissionGroups(SCOPE_GROUPS)}
          value={value}
          onChange={setValue}
        />
      </div>
    );
  },
};
