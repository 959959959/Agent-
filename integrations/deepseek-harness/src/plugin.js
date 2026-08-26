import { LiveClipClient } from './live_clip_client.js'

export const name = 'live-clip-agent-tools'
export const inject = ['tools']

function validateArgs(args, parameters, required) {
  if (!args || typeof args !== 'object' || Array.isArray(args)) throw new Error('Tool arguments must be an object')
  for (const key of required) {
    if (!(key in args)) throw new Error(`Missing required argument: ${key}`)
  }
  for (const [key, value] of Object.entries(args)) {
    const schema = parameters[key]
    if (!schema) throw new Error(`Unknown argument: ${key}`)
    if (schema.type === 'string' && typeof value !== 'string') throw new Error(`${key} must be a string`)
    if (schema.enum && !schema.enum.includes(value)) throw new Error(`${key} has an unsupported value`)
  }
}

function jsonTool({ name, description, parameters = {}, required = [], execute }) {
  // Register a plain ToolDefinition instead of importing dsh-tools.  DSH
  // 0.1.1-rc.2 has a known scheduler Symbol split when an out-of-tree plugin
  // resolves a second physical dsh-tools copy.  Keeping this plugin dependency-
  // free makes it use the host ToolRuntime exclusively.
  return {
    name,
    description,
    parameters: {
      type: 'object', properties: parameters, required, additionalProperties: false,
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    async execute(args) {
      validateArgs(args, parameters, required)
      return JSON.stringify(await execute(args), null, 2)
    },
  }
}

export function apply(ctx) {
  const client = new LiveClipClient({
    baseUrl: process.env.LIVE_CLIP_BASE_URL,
    allowMutations: process.env.LIVE_CLIP_DSH_ALLOW_MUTATIONS === '1',
  })

  ctx.tools.register(jsonTool({
    name: 'live_clip_capabilities',
    description: 'Inspect the local editing client, safe tool manifest, enabled skills, model routes, queue, and environment. Never returns credentials or the local session token.',
    execute: () => client.capabilities(),
  }))

  ctx.tools.register(jsonTool({
    name: 'live_clip_jobs',
    description: 'Read a sanitized summary of recent local editing jobs or one job. This tool does not mutate drafts or the queue.',
    parameters: {
      jobId: { type: 'string', description: 'Optional exact job id.' },
    },
    execute: args => client.jobs(args.jobId),
  }))

  ctx.tools.register(jsonTool({
    name: 'live_clip_submit',
    description: 'Submit one video to the existing audited Windows Agent API. Disabled in the default planning canary; enable explicitly only after review.',
    parameters: {
      message: { type: 'string', description: 'Editing objective.' },
      videoPath: { type: 'string', description: 'Existing video path on the controlled Windows machine.' },
      skillPath: { type: 'string' },
      stylePath: { type: 'string' },
      manifestPath: { type: 'string' },
      modelProfilePath: { type: 'string' },
      mode: { type: 'string', enum: ['production', 'prepare', 'preview'] },
    },
    required: ['message', 'videoPath'],
    execute: args => client.submit(args),
  }))

  ctx.tools.register(jsonTool({
    name: 'live_clip_control_job',
    description: 'Request one existing safe recovery action through the local client. Disabled in the default planning canary.',
    parameters: {
      jobId: { type: 'string' },
      action: {
        type: 'string',
        enum: ['retry', 'resume', 'recover', 'retry-checkpoint'],
      },
    },
    required: ['jobId', 'action'],
    execute: args => client.control(args.jobId, args.action),
  }))
}
