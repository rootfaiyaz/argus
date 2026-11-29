---
name: access-control-testing
description: Role-based broken access control (BAC) testing. Build a role x endpoint x method matrix, then test horizontal IDOR/BOLA, vertical admin-vs-low-priv (BFLA), field-level mass assignment, tenant isolation, and token/session trust. Use after web-recon has mapped the surface; record every item with track and every confirmed issue with finding.
metadata:
  version: "1.0.0"
---
# Access control testing (BAC)

Authorization is enforced by the server, per object and per action. The UI hiding a button, a
403 on one route, or a 200 on another proves nothing by itself. A finding needs two identities
and one of: another user's data returned, or another user's state changed.

## 0. Inputs you need before testing

- At least two accounts at the same privilege level (user A, user B), one admin, and an
  anonymous session. Two same-role accounts are what catch horizontal bugs; admin vs user only
  catches vertical bugs.
- The session material for each: cookies, bearer token, API key, custom headers.
- The endpoint inventory from web-recon (`track` items), plus the OpenAPI/Swagger doc, GraphQL
  schema, or the JS bundle route table.
- The data classification: which fields are sensitive (PII, tokens, billing, private notes).

If the operator gave you only one account per role, say so: horizontal testing is not possible
with one user per role, and vertical testing alone misses the most common BAC bug.

## 1. Set up isolated sessions

One browser Space per identity, or one curl cookie jar per identity. Never reuse the admin
session for a low-priv request; a contaminated jar produces false negatives and false positives.

ego-browser pattern (one Space per role):

```js
const task = await taskSpace('BAC: admin session');
const page = task.page('p1');
await page.goto('https://target.example/login');
// fill and submit the real login form, then read the token
console.log(await page.evaluate(() => JSON.stringify({
  local: {...localStorage}, session: {...sessionStorage}, cookie: document.cookie
})));
await task.finish({ keep: [] });
```

Load `ego-browser skill` once for the exact API of the installed version. For pure HTTP
targets, curl with `-c/-b` jars is faster and produces cleaner evidence.

Record each identity with `track("auth: admin", "tested", "cookie jar A")`.

## 2. Build the matrix before sending a single test request

For every endpoint x method x object, write one line:
`METHOD /path/{object} | identity -> target object | expected | observed`

Track each line as a separate item, for example:

- `GET /api/orders/{id} | userA -> userB order | expect 403/404`
- `PATCH /api/users/{id} | userA -> userB profile | expect 403`
- `POST /api/admin/users | low-priv -> create user | expect 403`
- `GET /api/v1/admin/audit | low-priv | expect 403`

Use the real object IDs you captured, not placeholders. Build the inventory from:

- the browser network log and JS bundle (`fetch(`, `axios`, `/api/`, route tables)
- OpenAPI/Swagger (`/openapi.json`, `/swagger.json`, `/api-docs`)
- GraphQL introspection and the schema's mutations
- the admin UI's own requests, captured while logged in as admin

## 3. Test in this order

### A. Baseline

Call each endpoint with the identity that should be allowed. A baseline that fails means the
request shape is wrong, not that access control is strong. Fix the request first.

### B. Horizontal read (IDOR/BOLA)

Use userA's token, request userB's object ID. Compare the response body to userB's own
baseline. A finding only if userB's data comes back, not merely if the status is 200. `404` and
`403` are both acceptable denials; do not report the difference between them unless it leaks
object existence with sensitive meaning.

### C. Horizontal write

PATCH/PUT/DELETE userB's object with userA's token. Prefer a canary object you created for this
test (a draft, a test record) over a real user's data. For destructive verbs, use the target's
own test tenant or a record you own. After the request, re-read the object as userB to prove the
state changed. A 200 with an unchanged object is not a finding.

### D. Vertical (BFLA, admin vs low-priv)

With the low-priv token, replay every admin request captured from the admin UI and every admin
route found in the bundle. Try:

- the exact method, then method swap (`GET` -> `POST/PUT/PATCH/DELETE`)
- path variants: trailing slash, case, `//`, `%2f`, version prefixes (`/api/v1` vs `/api/internal`)
- alternate hosts and ports from the JS config
- the admin endpoint without the admin-only query parameter

A low-priv 200 with admin data or a state change is a finding. A 200 that returns the same
public data as anonymous is not.

### E. Field-level and mass assignment

Send the low-priv request with extra fields: `role`, `roles`, `is_admin`, `isAdmin`, `tenant_id`,
`org_id`, `owner_id`, `user_id`, `price`, `balance`, `status`, `approved`, `permissions`.
Then re-read as the low-priv user and as admin. A field that changes privilege or another user's
data is a finding. Also inspect responses for over-exposure: `password_hash`, `mfa_secret`,
`internal_notes`, other users' emails, full tenant lists, sequential IDs.

### F. Object identifier quality

Classify each ID: sequential integer, UUID v1 (time-ordered), UUID v4, base64/hashid, composite.
For sequential and v1, test neighbor IDs and report the enumeration surface. For opaque IDs,
test the ID from another tenant and from a deleted object.

### G. Token and session trust

- Swap userA's cookie/token into userB's browser session and replay a request. If the server
  accepts it, the session is not bound to the browser; that is only a finding if it crosses an
  identity boundary or bypasses MFA, not merely because bearer tokens are bearer tokens.
- Decode the JWT (header, payload). Check whether the server accepts `alg: none`, a changed
  `sub`/`role` with the original signature, or an expired token. Do not spend long on crypto
  unless the app invites it.
- Try client-supplied identity headers: `X-User-Id`, `X-Role`, `X-Tenant`, `X-Forwarded-User`.
  A server that trusts them is a critical finding.
- Test logout and password change: does the old token still work? Does a password reset
  invalidate other sessions?

### H. GraphQL

Introspect the schema. For every mutation and every object field, test with the low-priv token.
Use `node(id:)` with another user's global ID, aliases to batch many IDs in one request, and
variables that reference another tenant. Check field-level resolvers, not only the query root.
A `null` for a forbidden field is a denial; the full object is a finding.

### I. Multi-tenant and state machines

Test tenant headers/paths (`X-Tenant`, `/t/{tenant}/`), cross-tenant object IDs, invitation
acceptance, order status transitions, refund/approval flows, and password reset tokens.
Authorization bugs often live in the transition, not the read.

## 4. False positives to rule out before recording

- Public or intentionally shared data (public profiles, org-wide directories).
- The response is your own object because the request still carried your ID.
- A cached response from the allowed identity.
- A 200 with an error envelope, empty list, or the same public payload.
- Frontend-only gating (hidden nav, disabled button, CORS) with no server-side check.
- CSRF, clickjacking, and open redirect are different classes; do not file them as BAC.
- UUID v4 that returns 404 for every neighbor: no enumeration, not a finding by itself.

## 5. Evidence standard

Record with `finding` only when you can attach:

- the attacker request (method, path, headers, body, identity)
- the victim request that proves the object belongs to another identity
- both responses, with the sensitive data or changed state visible
- the exact reproduction steps and the object IDs
- a one-line fix recommendation (server-side object ownership check, role check on the specific
  action, tenant scoping, allow-list of writable fields)

Redact real secrets and PII from the report body. Keep the raw pair in the engagement file.

Severity guide:

- Critical: cross-tenant or admin write, privilege escalation to admin, account takeover, full
  PII dump.
- High: cross-user read of sensitive data, admin function reachable by low-priv, auth bypass on
  a sensitive action.
- Medium: limited metadata exposure, low-sensitivity cross-user read, gated action that still
  needs a second condition.
- Low: UI-only exposure, non-sensitive internal fields.
- Info: hardening advice with no data or state impact.

## 6. Coverage and stopping rule

`track` every matrix line before testing. Test in batches, `finding` immediately, and run
`coverage` before concluding. Every `todo` must become `tested`, `gated`, `vuln`, or `na` with a
reason. Do not stop after the first finding: the second role and the write path are where the
critical bugs usually are.

## 7. Quick recipes

Two-session curl:

```sh
curl -s -b admin.jar  https://target/api/admin/users -o admin.json -w '%{http_code}\n'
curl -s -b userA.jar  https://target/api/admin/users -o userA.json -w '%{http_code}\n'
```

Forced browsing with the low-priv cookie:

```sh
ffuf -u https://target/FUZZ -w routes.txt -b "$(cat userA.cookie)" -mc all -fr '403|404' -o ffuf.json
```

JWT decode:

```sh
cut -d. -f2 <<< "$TOKEN" | tr '_-' '/+' | base64 -d 2>/dev/null | jq .
```

GraphQL introspection:

```sh
curl -s https://target/graphql -H 'Content-Type: application/json' \
  -b userA.jar -d '{"query":"{__schema{types{name fields{name}}}}"}' | jq .
```

## 8. Scope and safety

Only test hosts and paths the operator put in scope. Use accounts you created for the test. For
write tests, use canary records you own; never modify real user data, and never run destructive
verbs against production without explicit approval. Respect the program's rate limits. If a test
would cross a tenant or a real user boundary, stop and ask.
