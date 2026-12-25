import { COOKIE_NAME, ONE_YEAR_MS, OAUTH_STATE_COOKIE, decodeOAuthState, encodeOAuthState } from "@shared/const";
import { parse as parseCookieHeader } from "cookie";
import { randomUUID } from "crypto";
import type { Express, Request, Response } from "express";
import { getSessionCookieOptions } from "./cookies";
import { classifyAuthError, sdk, type OAuthUser } from "./sdk";

function getQueryParam(req: Request, key: string): string | undefined {
  const value = req.query[key];
  return typeof value === "string" ? value : undefined;
}

// The platform proxy hands over an internal Host and scheme: the browser's
// origin is HTTPS on X-Forwarded-Host. Only a direct loopback request is HTTP.
export function publicOrigin(req: Request): string {
  const host = String(req.headers["x-forwarded-host"] ?? req.headers.host ?? "").split(",")[0].trim();
  return `${/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host) ? "http" : "https"}://${host}`;
}

// Every sign-in method ends here: store the user, issue the app session and
// return home. Another identity provider's callback calls this with its openId.
export async function finishLogin(req: Request, res: Response, user: OAuthUser, sessionMs = ONE_YEAR_MS) {
  await sdk.syncOAuthUser(user);
  const sessionToken = await sdk.createSessionToken(user.openId, { name: user.name || "", expiresInMs: sessionMs });
  res.cookie(COOKIE_NAME, sessionToken, { ...getSessionCookieOptions(req), maxAge: sessionMs });
  res.redirect(302, "/");
}

const assertionRejected = (error: unknown) =>
  String(
    (error as { response?: { data?: { message?: unknown } } } | null)?.response?.data?.message ?? ""
  ).includes("invalid_client");

// Logs a code only: the error object carries the request body, which holds the
// client assertion.
function logPlatformError(label: string, error: unknown) {
  const hint = assertionRejected(error)
    ? ": the platform rejected this server's client assertion; check MANUS_JWT_SECRET and MANUS_OAUTH_API_URL"
    : "";
  console.error(`${label} (${classifyAuthError(error)})${hint}`);
}

function clearOAuthState(res: Response) {
  res.clearCookie(OAUTH_STATE_COOKIE, { path: "/", secure: true, sameSite: "none" });
}

// A sign-in that did not complete returns to the app's own page, which shows it.
function loginFailed(res: Response, reason: "access_denied" | "provider_disabled" | "server_error") {
  res.redirect(302, `/?login_error=${reason}`);
}

export function registerOAuthRoutes(app: Express) {
  // Google, Microsoft and GitHub: the app's own button navigates here and lands
  // on the provider, with the same state protection startLogin() sets up.
  app.get("/api/oauth/start", async (req: Request, res: Response) => {
    const provider = getQueryParam(req, "provider");
    if (provider !== "google" && provider !== "microsoft" && provider !== "github") {
      res.status(400).json({ error: "provider must be google, microsoft or github" });
      return;
    }

    const redirectUri = `${publicOrigin(req)}/api/oauth/callback`;
    const nonce = randomUUID();
    try {
      const redirectUrl = await sdk.startProviderLogin(provider, redirectUri, encodeOAuthState({ redirectUri, nonce }));
      // Not HttpOnly: startLogin() overwrites this cookie from the browser,
      // which script cannot do to an HttpOnly cookie. It outlives the provider
      // page and the platform's consent page, which allow ten minutes each.
      res.cookie(OAUTH_STATE_COOKIE, nonce, { path: "/", maxAge: 1_800_000, secure: true, sameSite: "none" });
      res.redirect(302, redirectUrl);
    } catch (error) {
      logPlatformError("[OAuth] Start failed", error);
      // 403: the provider is not enabled for this project.
      loginFailed(res, classifyAuthError(error) === "HTTP_403" ? "provider_disabled" : "server_error");
    }
  });

  app.get("/api/oauth/callback", async (req: Request, res: Response) => {
    const code = getQueryParam(req, "code");
    const state = getQueryParam(req, "state");
    const loginError = getQueryParam(req, "error");

    // A failed or cancelled provider sign-in returns here without a code.
    // Anyone can send this request, so only known values pass through.
    if (loginError && !code) {
      // With the project's own OAuth app, error_description is the provider's
      // error code, e.g. invalid_client for a wrong client secret.
      const description = getQueryParam(req, "error_description");
      if (description && /^[a-z_]{1,64}$/.test(description)) {
        console.error("[OAuth] Provider rejected the sign-in:", description);
      }
      clearOAuthState(res);
      loginFailed(res, loginError === "access_denied" ? "access_denied" : "server_error");
      return;
    }

    if (!code || !state) {
      res.status(400).json({ error: "code and state are required" });
      return;
    }

    // CSRF guard: the nonce in `state` must match the one-time cookie set by
    // the browser that began this login (startLogin or /api/oauth/start). An
    // attacker can forge `state`, but cannot plant this cookie in the victim's
    // browser.
    const { nonce } = decodeOAuthState(state);
    const expectedNonce = parseCookieHeader(req.headers.cookie ?? "")[OAUTH_STATE_COOKIE];
    if (!nonce || nonce !== expectedNonce) {
      loginFailed(res, "server_error");
      return;
    }
    clearOAuthState(res);

    try {
      const tokenResponse = await sdk.exchangeCodeForToken(code, state);
      const userInfo = await sdk.getUserInfo(tokenResponse.accessToken);

      if (!userInfo.openId) {
        res.status(400).json({ error: "openId missing from user info" });
        return;
      }

      await finishLogin(req, res, userInfo);
    } catch (error) {
      logPlatformError("[OAuth] Callback failed", error);
      loginFailed(res, "server_error");
    }
  });
}
