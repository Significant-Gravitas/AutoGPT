import { signInErrorCopy } from "../helpers";

describe("signInErrorCopy", () => {
  it("keeps the email copy for a wrong password", () => {
    expect(signInErrorCopy({ status: 401 }, "email")).toBe(
      "Wrong email or password.",
    );
  });

  it("never blames the password for a refused Google or Apple token", () => {
    expect(
      signInErrorCopy({ status: 401, code: "INVALID_TOKEN" }, "google"),
    ).toBe("Couldn't sign in with Google. Try again.");
  });

  it("says when the server has no such provider", () => {
    expect(
      signInErrorCopy({ status: 404, code: "PROVIDER_NOT_FOUND" }, "apple"),
    ).toMatch(/doesn't offer Apple sign-in/);
  });

  it.each([
    // The auth service's refusal of a sign-in that would need an emailed code.
    { status: 403, code: "account_not_linked", message: "account_not_linked" },
    // An address the provider didn't verify.
    { status: 403, code: "account_not_linked", message: "" },
    // Better Auth's own.
    { status: 401, code: "OAUTH_LINK_ERROR", message: "account not linked" },
  ])(
    "points an account that can't take the provider yet to its password (%o)",
    (failure) => {
      expect(signInErrorCopy(failure, "google")).toBe(
        "Couldn't sign you in with that Google account. If you already have an AutoGPT account, sign in with your email and password.",
      );
    },
  );

  it("names Microsoft when it refuses the account", () => {
    expect(
      signInErrorCopy(
        { status: 403, code: "account_not_linked", message: "" },
        "microsoft",
      ),
    ).toMatch(/^Couldn't sign you in with that Microsoft account\./);
  });

  it("shows the server's own words for a refusal it explains", () => {
    const message = "New account registration is not allowed at this time.";
    expect(
      signInErrorCopy(
        { status: 403, code: "SIGN_UP_NOT_ALLOWED", message },
        "apple",
      ),
    ).toBe(message);
  });

  it("tells a provider failure apart from a lost connection", () => {
    expect(
      signInErrorCopy({ status: 0, code: "PROVIDER_ERROR" }, "apple"),
    ).toBe("Couldn't sign in with Apple. Try again.");
    expect(signInErrorCopy(null, "apple")).toMatch(/Can't reach AutoGPT/);
  });
});
