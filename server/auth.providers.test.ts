import express from "express";
import { jwtVerify } from "jose";
import type { AddressInfo } from "net";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { COOKIE_NAME, OAUTH_STATE_COOKIE, decodeOAuthState, encodeOAuthState } from "../shared/const";
import { registerOAuthRoutes } from "./_core/oauth";
import { sdk } from "./_core/sdk";
import * as db from "./db";

vi.mock("./db", () => ({ upsertUser: vi.fn(), getUserByOpenId: vi.fn() }));

const SECRET = "unit-test-signing-key-never-deployed";
const RPC = "/webdev.v1.WebDevAuthPublicService/";
const ASSERTION = {
  clientAssertionType: "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
  clientAssertion: expect.any(String),
};

type PlatformCall = (path: string, body: Record<string, unknown>) => Promise<{ data: unknown }>;
const platformError = (status: number, message = "") =>
  Object.assign(new Error(`Request failed with status code ${status}`), { isAxiosError: true, response: { status, data: { message } } });

let post: ReturnType<typeof vi.fn<PlatformCall>>;
let origin: string;
let close: () => void;

// The app as the browser reaches it through the platform proxy.
const app = (path: string, init: RequestInit = {}) =>
  fetch(origin + path, { redirect: "manual", ...init, headers: { "x-forwarded-host": "app.example", ...init.headers } });

beforeEach(() => {
  vi.stubEnv("MANUS_PROJECT_ID", "project-test");
  vi.stubEnv("MANUS_JWT_SECRET", SECRET);
  vi.stubEnv("MANUS_OAUTH_API_URL", "https://api.example");
  post = vi.fn<PlatformCall>();
  vi.spyOn((sdk as any).client, "post").mockImplementation(post as never);
  const server = express();
  registerOAuthRoutes(server);
  const listener = server.listen(0);
  origin = `http://127.0.0.1:${(listener.address() as AddressInfo).port}`;
  close = () => listener.close();
});
afterEach(() => { close(); vi.unstubAllEnvs(); vi.restoreAllMocks(); vi.mocked(db.upsertUser).mockClear(); });

describe("login providers", () => {
  it("signs a single-use client assertion for this project and the platform API", async () => {
    const first = await sdk.createClientAssertion();
    const { payload } = await jwtVerify(first.clientAssertion, new TextEncoder().encode(SECRET), {
      algorithms: ["HS256"], issuer: "project-test", subject: "project-test", audience: "https://api.example",
    });
    expect(first.clientAssertionType).toBe(ASSERTION.clientAssertionType);
    expect(payload.exp! - Date.now() / 1000).toBeLessThanOrEqual(60);
    expect(payload.jti).toBeTruthy();
    const { payload: second } = await jwtVerify((await sdk.createClientAssertion()).clientAssertion, new TextEncoder().encode(SECRET));
    expect(second.jti).not.toBe(payload.jti);
  });

  it("sends the browser from /api/oauth/start straight to the provider, bound to a state cookie", async () => {
    post.mockResolvedValue({ data: { redirectUrl: "https://accounts.example/authorize?client_id=platform" } });
    const response = await app("/api/oauth/start?provider=google&redirectUri=https://evil.example/");
    expect(response.status).toBe(302);
    expect(response.headers.get("location")).toBe("https://accounts.example/authorize?client_id=platform");
    const [path, body] = post.mock.calls[0];
    expect(path).toBe(`${RPC}StartProviderLogin`);
    expect(body).toEqual({
      projectId: "project-test", provider: "WEBDEV_LOGIN_PROVIDER_GOOGLE",
      redirectUri: "https://app.example/api/oauth/callback", state: expect.any(String), ...ASSERTION,
    });
    const { redirectUri, nonce } = decodeOAuthState(String(body.state));
    expect(redirectUri).toBe("https://app.example/api/oauth/callback");
    expect(response.headers.get("set-cookie")).toContain(`${OAUTH_STATE_COOKIE}=${nonce}; Max-Age=1800;`);
  });

  it("refuses providers that /api/oauth/start does not serve, and reports a platform refusal to the app", async () => {
    for (const query of ["", "?provider=manus", "?provider=apple"]) {
      expect((await app(`/api/oauth/start${query}`)).status).toBe(400);
    }
    expect(post).not.toHaveBeenCalled();
    post.mockRejectedValue(platformError(403));
    const response = await app("/api/oauth/start?provider=github");
    expect([response.status, response.headers.get("location")]).toEqual([302, "/?login_error=provider_disabled"]);
    expect(response.headers.get("set-cookie")).toBeNull();
  });

  it("returns a failed or cancelled provider sign-in to the app's own page", async () => {
    const response = await app("/api/oauth/callback?error=access_denied&state=anything");
    expect([response.status, response.headers.get("location")]).toEqual([302, "/?login_error=access_denied"]);
    expect(response.headers.get("set-cookie")).toMatch(new RegExp(`^${OAUTH_STATE_COOKIE}=;`));
    expect(post).not.toHaveBeenCalled();
  });

  it("passes on only known reasons and provider error codes from the callback's query", async () => {
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    const forged = await app(`/api/oauth/callback?error=${encodeURIComponent("Your account is locked")}&error_description=${encodeURIComponent("call 555\nnow")}`);
    expect(forged.headers.get("location")).toBe("/?login_error=server_error");
    expect(logged).not.toHaveBeenCalled();
    const rejected = await app("/api/oauth/callback?error=server_error&error_description=invalid_client");
    expect(rejected.headers.get("location")).toBe("/?login_error=server_error");
    expect(logged.mock.calls).toEqual([["[OAuth] Provider rejected the sign-in:", "invalid_client"]]);
  });

  it("returns a callback with a foreign state or a refused code to the app's own page, signed out", async () => {
    const redirectUri = "https://app.example/api/oauth/callback";
    const callback = `/api/oauth/callback?code=code-test&state=${encodeURIComponent(encodeOAuthState({ redirectUri, nonce: "nonce-test" }))}`;
    for (const cookie of [undefined, `${OAUTH_STATE_COOKIE}=another-nonce`]) {
      const response = await app(callback, { headers: cookie ? { cookie } : {} });
      expect([response.status, response.headers.get("location")]).toEqual([302, "/?login_error=server_error"]);
      expect(response.headers.get("set-cookie")).toBeNull();
    }
    expect(post).not.toHaveBeenCalled();

    vi.spyOn(console, "error").mockImplementation(() => {});
    post.mockRejectedValue(platformError(400));
    const response = await app(callback, { headers: { cookie: `${OAUTH_STATE_COOKIE}=nonce-test` } });
    expect([response.status, response.headers.get("location")]).toEqual([302, "/?login_error=server_error"]);
    expect(response.headers.get("set-cookie")).not.toContain(COOKIE_NAME);
    expect(db.upsertUser).not.toHaveBeenCalled();
  });

  it("signs the visitor in when the provider callback returns a code", async () => {
    post.mockResolvedValueOnce({ data: { accessToken: "access-test" } })
      .mockResolvedValueOnce({ data: { openId: "google-user", name: "Ada", email: "ada@example.com", loginProvider: "google", teamRole: "admin" } });
    const redirectUri = "https://app.example/api/oauth/callback";
    const state = encodeOAuthState({ redirectUri, nonce: "nonce-test" });
    const response = await app(`/api/oauth/callback?code=code-test&state=${encodeURIComponent(state)}`, { headers: { cookie: `${OAUTH_STATE_COOKIE}=nonce-test` } });
    expect([response.status, response.headers.get("location")]).toEqual([302, "/"]);
    expect(post.mock.calls[0]).toEqual([`${RPC}ExchangeToken`, { clientId: "project-test", grantType: "authorization_code", code: "code-test", redirectUri }]);
    expect(response.headers.get("set-cookie")).toContain(`${COOKIE_NAME}=`);
    expect(db.upsertUser).toHaveBeenCalledWith(expect.objectContaining({ openId: "google-user", loginMethod: "google", teamRole: "admin" }));
  });

  it("asks the platform to delete what it stores for a user", async () => {
    post.mockResolvedValueOnce({ data: {} });
    await sdk.deleteUser("google-user");
    expect(post.mock.calls[0]).toEqual([`${RPC}DeleteUser`, { projectId: "project-test", openId: "google-user", ...ASSERTION }]);
  });

  it("logs a rejected client assertion as a server fault", async () => {
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    post.mockRejectedValue(platformError(401, "invalid_client: token signature is invalid"));
    const response = await app("/api/oauth/start?provider=google");
    expect([response.status, response.headers.get("location")]).toEqual([302, "/?login_error=server_error"]);
    expect(JSON.stringify(logged.mock.calls)).toContain("MANUS_JWT_SECRET");
  });
});
