# DeepSeek Harness integration

This directory is a canary integration with the official
`deepseek-ai/deepseek-harness` project. It replaces neither the editing business
code nor the Windows execution boundary.

## Boundary

```text
Desktop AgentCoordinator
  -> DeepSeek Harness headless (planning only)
       -> configured supervisor model
       -> live_clip_capabilities / live_clip_jobs (read only)
  -> existing JobRuntime queue
       -> deterministic editing graph
       -> Jianying + FFmpeg + draft/export + quality gates on Windows
```

The plugin also defines `live_clip_submit` and `live_clip_control_job` so the
same contract can be promoted later. They reject every call unless
`LIVE_CLIP_DSH_ALLOW_MUTATIONS=1`. The desktop adapter always supplies `0` in
this canary.

## Install and select

1. Run `scripts/setup_deepseek_harness.ps1` from PowerShell. If the system
   Node.js is older than 22.19, the script installs an isolated Node.js 24 under
   `.runtime` without replacing the system version.
2. Restart the desktop client.
3. Select **DeepSeek Harness（规划试点）** under Agent / 模型设置.

The adapter reuses the selected supervisor provider, model, endpoint, and the
credential already stored by Live Clip Agent. No key is written to the Cordis
file or command line. The child process receives it through an inherited
environment variable only.

## Security controls

- The Cordis overlay is applied last and disables the bundled shell,
  PowerShell, filesystem, editor, Web, subagent, workflow, and code-runtime
  surfaces.
- The plugin accepts only `http://127.0.0.1`, `http://localhost`, or
  `http://[::1]` client URLs.
- Bootstrap tokens and provider credentials are removed from model-visible
  capability results. Default absolute paths are also not returned.
- Job mutations still pass through the existing local HTTP API, action
  allowlists, queue, checkpoints, draft validation, and quality gates.
- Any Harness startup, provider, timeout, schema, or JSON error is caught by
  `AgentCoordinator`; the original deterministic plan remains active.

## Version posture

The dependency is pinned to `@deepseek-ai/dsh@0.1.1-rc.2`. It is a developer
preview with compatibility-breaking changes expected. This plugin deliberately
does not import `@deepseek-ai/dsh-tools`: the RC has a known dual-module-instance
problem where out-of-tree plugins can split the tool scheduler Symbol and fail
on the first tool call. A plain host `ToolDefinition` avoids creating that
second framework copy.

Before changing the pinned version, run:

```powershell
npm run check --prefix .\integrations\deepseek-harness
npm test --prefix .\integrations\deepseek-harness
.\scripts\setup_deepseek_harness.ps1
python -m unittest -v test_harness_runtime.py
```

Then perform one live planning request that calls `live_clip_capabilities` and
verify the DSH session log contains a successful `tool/result` followed by a
JSON object with `summary`, `steps`, and `risks`.

## Promotion criteria

Do not enable mutations by default until all of these are true:

- the pinned Harness release has a supported Windows-safe persistent SDK or
  transport, rather than one headless process per planning request;
- every mutating tool has an idempotency key and an integration test against a
  disposable draft;
- duplicate submissions and retry/recovery decisions are proven not to bypass
  the current execution graph or quality gates;
- the canary has an explicit version migration and rollback test.

Rollback is immediate: select `model_api` in the UI. Removing
`integrations/deepseek-harness/node_modules` only removes the optional runtime;
it does not change jobs, drafts, model profiles, or exported videos.
