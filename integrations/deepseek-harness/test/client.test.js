import assert from 'node:assert/strict'
import http from 'node:http'
import test from 'node:test'

import { LiveClipClient, normalizeBaseUrl } from '../src/live_clip_client.js'

test('only loopback HTTP endpoints are accepted', () => {
  assert.equal(normalizeBaseUrl('http://127.0.0.1:8765/'), 'http://127.0.0.1:8765')
  assert.throws(() => normalizeBaseUrl('https://example.com'), /loopback/)
})

test('capabilities remove the bootstrap token and credentials', async t => {
  const server = http.createServer((request, response) => {
    response.setHeader('Content-Type', 'application/json')
    response.end(JSON.stringify({
      token: 'must-not-leak', app: { version: 'test' }, queue: { running: false },
      environment: { ready: true }, agent_tools: { constraints: { arbitrary_shell: false } },
      skills: [{ id: 'fashion', name: 'Fashion', command: '/fashion', enabled: true }],
      model_profiles: [{ id: 'qwen', name: 'Qwen', valid: true, supervisor: { model: 'qwen-plus' } }],
      settings: { default_skill: 'skill.json' },
    }))
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  t.after(() => server.close())
  const address = server.address()
  const client = new LiveClipClient({ baseUrl: `http://127.0.0.1:${address.port}` })
  const result = await client.capabilities()
  assert.equal(result.environment.ready, true)
  assert.equal(JSON.stringify(result).includes('must-not-leak'), false)
  assert.equal(JSON.stringify(result).includes('skill.json'), false)
  assert.deepEqual(result.tools.constraints, { arbitrary_shell: false })
})

test('mutating tools are off by default', async () => {
  const client = new LiveClipClient()
  await assert.rejects(() => client.submit({}), /mutations are disabled/)
  await assert.rejects(() => client.control('job', 'retry'), /mutations are disabled/)
})
