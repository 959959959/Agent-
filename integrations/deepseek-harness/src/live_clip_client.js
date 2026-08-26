const DEFAULT_TIMEOUT_MS = 10_000
const MAX_RESPONSE_CHARS = 2_000_000

export function normalizeBaseUrl(raw = 'http://127.0.0.1:8765') {
  const url = new URL(raw)
  const loopback = new Set(['127.0.0.1', 'localhost', '[::1]'])
  if (url.protocol !== 'http:' || !loopback.has(url.hostname)) {
    throw new Error('LIVE_CLIP_BASE_URL must be a local HTTP loopback URL')
  }
  return url.toString().replace(/\/$/, '')
}

async function readJson(response) {
  const text = await response.text()
  if (text.length > MAX_RESPONSE_CHARS) throw new Error('Live Clip response exceeded the size limit')
  let payload
  try {
    payload = JSON.parse(text)
  } catch {
    throw new Error(`Live Clip returned non-JSON HTTP ${response.status}`)
  }
  if (!response.ok) throw new Error(String(payload.error || payload.message || `HTTP ${response.status}`))
  return payload
}

export class LiveClipClient {
  constructor({ baseUrl, allowMutations = false, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl)
    this.allowMutations = Boolean(allowMutations)
    this.timeoutMs = timeoutMs
    this.bootstrapCache = null
  }

  async request(path, { method = 'GET', body, authorized = false } = {}) {
    const headers = { Accept: 'application/json' }
    if (body !== undefined) headers['Content-Type'] = 'application/json'
    if (authorized) {
      const bootstrap = await this.bootstrap()
      headers['X-Live-Clip-Token'] = bootstrap.token
    }
    const response = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(this.timeoutMs),
    })
    return readJson(response)
  }

  async bootstrap() {
    if (!this.bootstrapCache) this.bootstrapCache = await this.request('/api/bootstrap')
    return this.bootstrapCache
  }

  async capabilities() {
    const data = await this.bootstrap()
    return {
      app: data.app,
      queue: data.queue,
      environment: {
        ready: data.environment?.ready,
        mode: data.environment?.mode,
        errors: data.environment?.errors || [],
        warnings: data.environment?.warnings || [],
      },
      tools: data.agent_tools,
      skills: (data.skills || []).filter(item => item.enabled !== false).map(item => ({
        id: item.id, name: item.name, command: item.command,
      })),
      modelProfiles: (data.model_profiles || []).filter(item => item.valid !== false).map(item => ({
        id: item.id, name: item.name, supervisor: item.supervisor,
      })),
    }
  }

  async jobs(jobId) {
    const data = jobId
      ? await this.request(`/api/jobs/${encodeURIComponent(jobId)}`)
      : await this.request('/api/jobs')
    const rows = data.job ? [data.job] : (data.jobs || [])
    return rows.slice(0, 50).map(item => ({
      id: item.id,
      sourceName: String(item.video_path || '').split(/[\\/]/).pop(),
      status: item.status,
      currentStep: item.current_step,
      lastCompletedStep: item.last_completed_step,
      nextAction: item.next_action,
      mediaExportStatus: item.media_export_status,
      editorCleanupStatus: item.editor_cleanup_status,
      error: item.error ? String(item.error).slice(0, 1200) : null,
    }))
  }

  assertMutationsAllowed() {
    if (!this.allowMutations) {
      throw new Error('Live Clip mutations are disabled for this Harness canary')
    }
  }

  async submit(payload) {
    this.assertMutationsAllowed()
    const bootstrap = await this.bootstrap()
    const defaults = bootstrap.settings || {}
    return this.request('/api/agent/submit', {
      method: 'POST', authorized: true,
      body: {
        message: payload.message,
        video_path: payload.videoPath,
        skill_path: payload.skillPath || defaults.default_skill,
        style_path: payload.stylePath || defaults.default_style,
        manifest_path: payload.manifestPath || defaults.default_manifest,
        model_profile_path: payload.modelProfilePath || defaults.default_model_profile,
        platform: 'windows',
        mode: payload.mode || 'production',
      },
    })
  }

  async control(jobId, action) {
    this.assertMutationsAllowed()
    const allowed = new Set(['retry', 'resume', 'recover', 'retry-checkpoint'])
    if (!allowed.has(action)) throw new Error(`Unsupported controlled action: ${action}`)
    return this.request(`/api/jobs/${encodeURIComponent(jobId)}/${action}`, {
      method: 'POST', authorized: true, body: {},
    })
  }
}
