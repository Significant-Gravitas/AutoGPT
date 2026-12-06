import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test } from "vitest";
import Page from "../page";

describe("/", () => {
  test("names AutoGPT as the site's organization, with agpt.co's @id", () => {
    const html = renderToStaticMarkup(<Page />);

    const [, json] =
      html.match(/<script type="application\/ld\+json">(.*?)<\/script>/) ?? [];
    expect(JSON.parse(json ?? "null")).toMatchObject({
      "@context": "https://schema.org",
      "@type": "Organization",
      "@id": "https://agpt.co/#organization",
      name: "AutoGPT",
      url: "https://agpt.co/",
      logo: { url: "https://agpt.co/logo.png" },
      sameAs: expect.arrayContaining([
        "https://github.com/Significant-Gravitas/AutoGPT",
      ]),
    });
  });
});
