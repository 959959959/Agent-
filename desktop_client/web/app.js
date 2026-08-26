const state = { bootstrap: null, token: '', jobs: [], activeTab: 'agent', selectedLog: '', selectedReport: '', modalVideo: '', agentVideos: [], selectedSkill: '', pathPicker: null };

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
const api = async (path, options = {}) => {
  const headers = {'Content-Type': 'application/json', ...(options.headers || {})};
  if (state.token) headers['X-Live-Clip-Token'] = state.token;
  const response = await fetch(path, {...options, headers});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '请求失败');
  return data;
};
const toast = (message) => { const node = $('#toast'); node.textContent = message; node.classList.add('show'); clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove('show'), 2600); };
const formatTime = (value) => value ? new Date(value).toLocaleString('zh-CN', {month:'numeric', day:'numeric', hour:'2-digit', minute:'2-digit'}) : '—';
const statusLabel = {queued:'排队中', running:'处理中', paused:'已暂停 · 等待手动继续', interrupted:'执行进程中断', recovery_pending:'成片已完成 · 等待恢复剪映', completed:'整条任务成功', failed:'任务失败', cancelling:'停止中', cancelled:'已取消'};
const statusClass = (status) => ['recovery_pending','paused','interrupted'].includes(status) ? 'running' : (['queued','running','completed','failed','cancelled'].includes(status) ? status : 'queued');

function hydrateSelect(id, items, current, emptyLabel = '') {
  const node = $(id); if (!node) return;
  node.innerHTML = (emptyLabel ? `<option value="">${emptyLabel}</option>` : '') + items.map((item) => `<option value="${esc(item.path || item.id)}" data-id="${esc(item.id)}">${esc(item.name)}${item.version ? ` · v${esc(item.version)}` : ''}</option>`).join('');
  if (current) node.value = current;
}

function renderEnvironment(environment = state.bootstrap.environment) {
  const list = $('#environment-list'); if (!list) return;
  list.innerHTML = environment.checks.map((check) => `<div class="env-row"><i data-lucide="${check.ok ? 'check-circle-2' : 'circle-alert'}" class="${check.ok ? 'env-ok' : 'env-bad'}"></i><span class="env-name">${esc(check.name)}</span><small title="${esc(check.detail)}">${esc(check.detail)}</small></div>`).join('');
  window.lucide?.createIcons();
}

function renderJobs() {
  state.jobs = state.bootstrap.jobs || [];
  const queuePaused = !!state.bootstrap.queue?.paused;
  const counts = {queued:0,running:0,completed:0,failed:0}; state.jobs.forEach((job) => { if (counts[job.status] !== undefined) counts[job.status] += 1; });
  $('#queue-count').textContent = counts.queued + counts.running;
  $('#metric-queued').textContent = counts.queued; $('#metric-running').textContent = counts.running; $('#metric-completed').textContent = counts.completed; $('#metric-failed').textContent = counts.failed;
  $('#metric-queued-card').classList.toggle('queue-paused-metric', queuePaused && counts.queued > 0);
  $('#metric-running-card').classList.toggle('queue-draining-metric', queuePaused && counts.running > 0);
  $('#metric-queued-help').textContent = queuePaused && counts.queued > 0 ? '已冻结，不会启动' : '进入本地队列';
  $('#metric-running-help').textContent = queuePaused && counts.running > 0 ? '当前任务完成后停止调度' : '单并发保护剪映';
  $('#queue-caption').textContent = queuePaused
    ? (counts.running > 0 ? `队列已暂停 · 当前任务完成后，${counts.queued} 条待处理任务保持冻结` : `队列已暂停 · ${counts.queued} 条待处理任务保持冻结`)
    : '按创建时间倒序';
  const tbody = $('#job-list'); const empty = $('#empty-state');
  empty.classList.toggle('visible', state.jobs.length === 0); tbody.innerHTML = state.jobs.length ? state.jobs.map((job) => {
    const held = queuePaused && job.status === 'queued';
    const draining = queuePaused && job.status === 'running';
    const effectiveLabel = held ? '队列暂停中' : (draining ? '处理中 · 完成后暂停' : (statusLabel[job.status] || job.status));
    const effectiveClass = held ? 'queue-paused' : (draining ? 'queue-draining' : statusClass(job.status));
    const effectiveAction = held ? '等待启动队列' : (draining ? '当前任务安全完成后停止调度' : (job.next_action || (job.mode === 'prepare' ? '预演任务' : '等待执行')));
    return `<tr class="${held ? 'queue-held-row' : (draining ? 'queue-draining-row' : '')}"><td><div class="job-title"><span class="file-icon"><i data-lucide="file-video-2"></i></span><div><strong title="${esc(job.video_path)}">${esc(job.video_path.split(/[\\/]/).pop())}</strong><small>${esc(job.id.slice(0,12))} · 步骤 ${esc(job.current_step ?? 0)} · ${esc(effectiveAction)}</small></div></div></td><td>${job.platform === 'macos' ? 'macOS' : 'Windows'}</td><td><span class="status-pill ${effectiveClass}"><i></i>${effectiveLabel}</span></td><td>${formatTime(job.created_at)}</td><td><div class="row-actions"><button class="row-action" data-action="checkpoints" data-id="${job.id}" title="查看检查点"><i data-lucide="save"></i></button><button class="row-action" data-action="report" data-id="${job.id}" title="查看质量报告"><i data-lucide="shield-check"></i></button><button class="row-action" data-action="log" data-id="${job.id}" title="查看日志"><i data-lucide="scroll-text"></i></button>${['paused','interrupted'].includes(job.status) ? `<button class="row-action" data-action="resume" data-id="${job.id}" title="继续原任务"><i data-lucide="play"></i></button>` : ''}${job.status === 'recovery_pending' ? `<button class="row-action" data-action="recover" data-id="${job.id}" title="仅恢复剪映编辑器"><i data-lucide="monitor-up"></i></button>` : ''}${job.status === 'failed' && Number(job.current_step || 0) > 0 ? `<button class="row-action" data-action="retry-checkpoint" data-id="${job.id}" title="从当前检查点恢复，不重跑已完成步骤"><i data-lucide="step-forward"></i></button>` : ''}${['failed','cancelled'].includes(job.status) ? `<button class="row-action" data-action="retry" data-id="${job.id}" title="新建任务并从头执行"><i data-lucide="rotate-ccw"></i></button>` : ''}${['queued','running'].includes(job.status) ? `<button class="row-action" data-action="cancel" data-id="${job.id}" title="停止任务"><i data-lucide="square"></i></button>` : ''}</div></td></tr>`;
  }).join('') : '';
  const select = $('#log-job-select'); if (select) select.innerHTML = `<option value="">选择任务</option>` + state.jobs.map((job) => `<option value="${job.id}">${esc(job.video_path.split(/[\\/]/).pop())} · ${formatTime(job.created_at)}</option>`).join('');
  window.lucide?.createIcons();
  const latest = state.jobs[0]; if (latest) updateSnapshot(latest);
}

function renderQueueControl() {
  const queue = state.bootstrap.queue || {enabled:true,paused:false,pending_count:0,running_job_id:null};
  const pendingCount = state.jobs.filter((job) => job.status === 'queued').length;
  const runningJob = state.jobs.find((job) => job.status === 'running');
  const control = $('#queue-control-btn'); const stateNode = $('#queue-state');
  if (!control || !stateNode) return;
  stateNode.classList.toggle('paused', !!queue.paused);
  $('#queue-state-label').textContent = queue.paused ? '队列已暂停' : '队列运行中';
  $('#queue-state-detail').textContent = queue.paused
    ? (runningJob ? `当前任务会安全完成，${pendingCount} 条待处理任务保持冻结` : `保留 ${pendingCount} 条待处理任务`)
    : (runningJob ? '当前任务完成后继续下一条' : `等待启动 ${pendingCount} 条任务`);
  control.innerHTML = queue.paused ? '<i data-lucide="play"></i><span>启动队列</span>' : '<i data-lucide="pause"></i><span>暂停队列</span>';
  window.lucide?.createIcons();
}

function renderSkills() {
  const skills = state.bootstrap.skills || []; $('#skills-count').textContent = skills.length;
  const target = $('#skills-list'); if (!target) return;
  target.innerHTML = skills.map((skill, index) => `<button class="skill-card ${index === 0 ? 'active' : ''} ${skill.enabled ? '' : 'disabled-skill'}" data-skill-path="${esc(skill.path)}"><div><code>${esc(skill.command)}</code><span>${skill.enabled ? esc(skill.kind === 'installed' ? 'installed' : skill.kind) : '已禁用'}</span></div><strong>${esc(skill.name)}</strong><p>${esc(skill.description)}</p><small>${esc(skill.duration?.min_seconds)}–${esc(skill.duration?.max_seconds)} 秒 · v${esc(skill.version)} · 使用 ${esc(skill.use_count || 0)} 次</small></button>`).join('');
  if (skills.length) showSkill(skills[0].path); window.lucide?.createIcons();
}

function showSkill(path) {
  const skill = state.bootstrap.skills.find((item) => item.path === path); if (!skill) return;
  state.selectedSkill = path; $$('.skill-card').forEach((item) => item.classList.toggle('active', item.dataset.skillPath === path));
  $('#skill-detail').innerHTML = `<div class="skill-detail-head"><div><p class="eyebrow">${esc(skill.command)} · ${esc(skill.kind)}</p><h2>${esc(skill.name)}</h2></div><span class="lock-pill">v${esc(skill.version)}</span></div><p class="skill-description">${esc(skill.description)}</p><div class="skill-facts"><div><span>目标时长</span><strong>${esc(skill.duration?.target_seconds)} 秒</strong></div><div><span>模型能力</span><strong>${esc((skill.capabilities || []).join('、'))}</strong></div><div><span>使用次数</span><strong>${esc(skill.use_count || 0)} 次</strong></div></div><div class="skill-keywords"><span>触发关键词</span><p>${esc((skill.trigger_keywords || []).join('、') || '未声明')}</p></div><div class="skill-rule"><i data-lucide="shield-check"></i><span>禁止随机片段兜底；事实、字幕和价格必须可追溯到原素材。</span></div><div class="skill-actions"><button class="primary-button" data-use-skill="${esc(skill.path)}" ${skill.enabled ? '' : 'disabled'}><i data-lucide="terminal-square"></i>使用此 Skill</button><button class="secondary-button" data-skill-markdown="${esc(skill.id)}" ${skill.markdown_path ? '' : 'disabled'}>查看 SKILL.md</button><button class="secondary-button" data-skill-toggle="${esc(skill.id)}" data-enabled="${skill.enabled ? '0' : '1'}">${skill.enabled ? '禁用' : '启用'}</button>${skill.kind === 'installed' ? `<button class="danger-button" data-skill-delete="${esc(skill.id)}">删除</button>` : ''}<span>SHA-256 · ${esc(skill.sha256?.slice(0,16))}…</span></div><pre id="skill-markdown-preview" class="skill-markdown-preview" hidden></pre>`; window.lucide?.createIcons();
}

async function importSkill(mode) { const selected=await api('/api/dialog',{method:'POST',body:JSON.stringify({mode})}); if(!selected.path) return; await api('/api/skills/import',{method:'POST',body:JSON.stringify({path:selected.path})}); await refresh(); setTab('skills'); toast('Skill 已通过安全校验并导入'); }
async function toggleSkill(id, enabled) { await api(`/api/skills/${encodeURIComponent(id)}/enabled`,{method:'POST',body:JSON.stringify({enabled})}); await refresh(); setTab('skills'); toast(enabled ? 'Skill 已启用' : 'Skill 已禁用'); }
async function deleteSkill(id) { if(!confirm('删除已导入的 Skill？历史任务快照不会受影响。')) return; await api(`/api/skills/${encodeURIComponent(id)}/delete`,{method:'POST',body:'{}'}); await refresh(); setTab('skills'); toast('Skill 已删除'); }
async function showSkillMarkdown(id) { const data=await api(`/api/skills/${encodeURIComponent(id)}/markdown`); const node=$('#skill-markdown-preview'); node.textContent=data.markdown; node.hidden=false; }

function renderModelRoles() {
  const path = $('#automation-model-profile')?.value || $('#default-model-profile')?.value || state.bootstrap.settings.default_model_profile;
  const profile = state.bootstrap.model_profiles.find((item) => item.path === path); if (!profile) return;
  const labels = {asr_refine:'步骤3 · 音频校正',segment_classification:'步骤4 · 选片分类',vision_match:'步骤6 · 画面理解',subtitle_refine:'步骤7 · 字幕校正',quality_review:'质量复核'};
  $('#runtime-model').textContent = `${profile.supervisor.provider} / ${profile.supervisor.model}`;
  $('#model-role-grid').innerHTML = `<div><span>总控 Agent</span><strong>${esc(profile.supervisor.provider)} / ${esc(profile.supervisor.model)}</strong></div>` + Object.entries(labels).map(([role,label]) => { const spec=profile.steps[role]||{mode:'follow_supervisor'}; return `<div><span>${label}</span><strong>${spec.mode === 'follow_supervisor' ? '跟随总控' : `${esc(spec.provider)} / ${esc(spec.model)}`}</strong></div>`; }).join('');
}

const routeLabels={asr_refine:'步骤3 · 音频校正',segment_classification:'步骤4 · 选片分类',vision_match:'步骤6 · 画面理解',subtitle_refine:'步骤7 · 字幕校正',quality_review:'质量复核'};
function hydrateAgentModelSettings() {
  const settings=state.bootstrap.settings; const profiles=state.bootstrap.model_profiles||[]; const providers=state.bootstrap.providers||[];
  hydrateSelect('#automation-model-profile',profiles,$('#automation-model-profile')?.value||settings.default_model_profile);
  hydrateSelect('#supervisor-provider',providers,$('#supervisor-provider')?.value||'dashscope');
  const runtimeId=settings.global_agent_runtime||'model_api';
  $('#agent-runtime-list').innerHTML=(state.bootstrap.agent_runtimes||[]).map(item=>`<label class="runtime-choice ${item.id===runtimeId?'active':''} ${item.available?'':'disabled'}"><input type="radio" name="agent-runtime" value="${esc(item.id)}" ${item.id===runtimeId?'checked':''} ${item.available?'':'disabled'}><div><strong>${esc(item.name)}</strong><small>${esc(item.detail)}</small></div><b>${item.available?'可用':'不可用'}</b></label>`).join('');
  $('#global-agent-intervention').value=settings.global_agent_enabled===false?'disabled':(settings.global_agent_intervention||'supervise');
  $('#global-agent-effort').value=settings.global_agent_reasoning_effort||'high';
  $('#resume-incomplete-jobs').checked=!!settings.resume_incomplete_jobs;
  loadAutomationProfile();
}
function loadAutomationProfile() {
  const profile=state.bootstrap.model_profiles.find(item=>item.path===$('#automation-model-profile')?.value); if(!profile)return;
  $('#supervisor-provider').value=profile.supervisor.provider; $('#supervisor-model-id').value=profile.supervisor.model;
  const providers=state.bootstrap.providers||[];
  $('#automation-route-editor').innerHTML=Object.entries(routeLabels).map(([role,label])=>{const spec=profile.steps[role]||{mode:'follow_supervisor'};const follow=spec.mode==='follow_supervisor';return `<div class="route-row" data-route-role="${role}"><strong>${label}</strong><label>模式<select class="route-mode"><option value="follow_supervisor" ${follow?'selected':''}>跟随总控</option><option value="independent" ${follow?'':'selected'}>独立模型</option></select></label><label>Provider<select class="route-provider">${providers.map(p=>`<option value="${esc(p.id)}" ${p.id===(spec.provider||'dashscope')?'selected':''}>${esc(p.name)}</option>`).join('')}</select></label><label>模型 ID<input class="route-model" type="text" value="${esc(spec.model||'')}"></label></div>`}).join('');
  hydrateProfileIdentity(profile);
  renderModelRoles();
}

function hydrateProfileIdentity(profile) {
  const idInput=$('#profile-id'); const nameInput=$('#profile-name'); const button=$('#profile-save-btn');
  if (!idInput || !nameInput || !button || !profile) return;
  const idLabel=idInput.closest('label'); const nameLabel=nameInput.closest('label');
  if (idLabel) idLabel.childNodes[0].textContent='另存 Profile ID';
  if (nameLabel) nameLabel.childNodes[0].textContent='另存名称';
  idInput.placeholder=''; nameInput.placeholder='';
  if (profile.editable) {
    idInput.value=profile.id; nameInput.value=profile.name; idInput.readOnly=true;
    button.textContent='更新模型 Profile'; button.title='保存会更新当前自定义 Profile';
    return;
  }
  const existing=new Set((state.bootstrap.model_profiles||[]).map(item=>item.id));
  const root=`${profile.id}_custom`; let candidate=root; let suffix=2;
  while(existing.has(candidate)) candidate=`${root}_${suffix++}`;
  idInput.readOnly=false; idInput.value=candidate; nameInput.value=`${profile.name}（自定义）`;
  button.textContent='另存为自定义 Profile'; button.title='内置 Profile 不会被覆盖，将保存为新的自定义配置';
}
async function saveGlobalAgent() {
  const runtime=document.querySelector('input[name="agent-runtime"]:checked')?.value||'model_api'; const intervention=$('#global-agent-intervention').value;
  const payload={global_agent_enabled:intervention!=='disabled',global_agent_runtime:runtime,global_agent_intervention:intervention,global_agent_reasoning_effort:$('#global-agent-effort').value};
  const data=await api('/api/settings',{method:'POST',body:JSON.stringify(payload)}); state.bootstrap.settings=data.settings; hydrateAgentModelSettings(); toast('全局 Agent 设置已保存');
}

function renderAgentSession(session) {
  const messages = session?.messages || []; const target = $('#agent-messages'); if (!target || !messages.length) return;
  const decisions=(session.decisions||[]).map(item=>`<small>决策 · ${esc(item.action)}：${esc(item.reason)}${item.evidence?.failure_code?` · ${esc(item.evidence.failure_code)}`:''}</small>`).join('');
  target.innerHTML = messages.map((item) => `<div class="chat-message ${esc(item.role)}"><span>${item.role === 'user' ? '你' : 'Agent'}</span><div>${esc(item.content)}</div>${item.metadata?.skill ? `<small>参考 ${esc(item.metadata.skill)}</small>` : ''}</div>`).join('') + `<div class="agent-run-card"><div><span class="live-badge"><i></i>${session.status === 'executing' ? '执行中' : esc(session.status)}</span><strong>可追溯任务</strong><p>当前状态和 Agent 决策已持久化。</p>${decisions}</div><button class="text-button" data-tab-jump="queue">查看任务 <i data-lucide="arrow-right"></i></button></div>`;
  target.scrollTop = target.scrollHeight; window.lucide?.createIcons();
}

function renderSupervisorExperience() {
  const experience = state.bootstrap.agent_experience || {total:0,successes:0,failures:0,recent:[]};
  $('#experience-total').textContent = experience.total || 0;
  $('#experience-success').textContent = experience.successes || 0;
  $('#experience-failed').textContent = experience.failures || 0;
  const session = state.bootstrap.latest_agent_session;
  const decision = session?.decisions?.[session.decisions.length - 1];
  const target = $('#latest-supervisor-decision');
  if (target) target.innerHTML = decision
    ? `<span>最近判断 · ${esc(decision.action)}</span><p>${esc(decision.reason)}</p>`
    : '<span>最近判断</span><p>等待任务结果</p>';
  const tools = state.bootstrap.agent_tools;
  const note = document.querySelector('.runtime-note span');
  if (note && tools) note.textContent = `全流程 Agent 已注册 ${tools.client_tools.length} 个客户端工具和 ${tools.editing_tools.length} 个剪辑步骤；所有动作均保留证据并受门禁约束。`;
  if (session?.messages?.length && state.activeTab === 'agent') renderAgentSession(session);
}

function updateSnapshot(job) {
  if (!job) return;
  const skill = state.bootstrap.skills.find((item) => item.path === job.skill_path || item.id === job.skill_id); const style = state.bootstrap.styles.find((item) => item.path === job.style_path); const profile = state.bootstrap.model_profiles.find((item) => item.path === job.model_profile_path || item.id === job.model_profile_id);
  $('#snapshot-skill').textContent = skill?.name || job.skill_id || '—'; $('#snapshot-model').textContent = profile ? `${profile.supervisor.provider} / ${profile.supervisor.model}` : (job.model_profile_id || '—'); $('#snapshot-style').textContent = style?.name || '已锁定快照'; $('#snapshot-platform').textContent = job.platform === 'macos' ? 'macOS' : 'Windows';
}

function setTab(tab) { state.activeTab = tab; $$('.nav-item').forEach((item) => item.classList.toggle('active', item.dataset.tab === tab)); $$('.tab-panel').forEach((panel) => panel.classList.toggle('active', panel.id === `${tab}-tab`)); const titles = {agent:'Agent',skills:'Skills',queue:'任务队列',watch:'监控目录',reports:'质量报告',models:'Agent / 模型设置',settings:'运行设置',logs:'运行日志'}; $('#page-title').textContent = titles[tab] || 'Agent'; if (tab === 'reports') renderLatestReport(); if (tab === 'logs') loadLog(); }

async function refresh({hydrateForms = true} = {}) {
  const data = await api('/api/bootstrap');
  state.bootstrap = data; state.token = data.token; state.jobs = data.jobs;
  renderJobs(); renderQueueControl(); renderSkills(); renderEnvironment();
  // Background polling must not overwrite a user's unsaved model/provider choices.
  if (hydrateForms) {
    hydrateControls(); hydrateProvider(); hydrateAgentModelSettings();
  }
  renderSupervisorExperience();
  renderModelRoles();
}

async function toggleQueue() {
  const action = state.bootstrap.queue?.paused ? 'start' : 'pause';
  const data = await api(`/api/queue/${action}`, {method:'POST', body:'{}'});
  state.bootstrap.queue = data.queue;
  state.bootstrap.settings.queue_enabled = data.queue.enabled;
  renderJobs();
  renderQueueControl();
  toast(action === 'pause' ? (data.queue.running_job_id ? '队列已暂停，当前任务会安全完成' : '队列已暂停') : '队列已启动');
}

function hydrateControls() {
  const settings = state.bootstrap.settings; const platforms = [{id:'windows',name:'Windows · 剪映专业版'},{id:'macos',name:'macOS · CapCut/剪映'}]; const enabledSkills=(state.bootstrap.skills||[]).filter((item)=>item.enabled);
  hydrateSelect('#default-platform', platforms, settings.default_platform); hydrateSelect('#watch-platform', platforms, settings.default_platform); hydrateSelect('#job-platform', platforms, settings.default_platform); hydrateSelect('#default-skill', enabledSkills, settings.default_skill); hydrateSelect('#watch-skill', enabledSkills, settings.default_skill); hydrateSelect('#job-skill', enabledSkills, settings.default_skill); hydrateSelect('#agent-skill', enabledSkills, settings.default_skill); hydrateSelect('#default-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#watch-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#job-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#default-manifest', state.bootstrap.manifests, settings.default_manifest); hydrateSelect('#default-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#watch-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#job-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#agent-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); $('#watch-mode').value = settings.watch_mode || 'production'; $('#watch-enabled').checked = !!settings.watch_enabled; $('#watch-path-label').textContent = settings.watch_path || '尚未选择目录'; $('#watch-path-label').dataset.path = settings.watch_path || ''; if ($('#manual-watch-path') && document.activeElement !== $('#manual-watch-path')) $('#manual-watch-path').value = settings.watch_path || ''; $('#platform-name').textContent = state.bootstrap.app.platform === 'macos' ? 'macOS' : 'Windows'; $('#platform-mode').textContent = state.bootstrap.app.platform === 'macos' ? 'CapCut 辅助功能适配' : '本地剪映适配'; $('#platform-icon').innerHTML = `<i data-lucide="${state.bootstrap.app.platform === 'macos' ? 'apple' : 'monitor'}"></i>`; window.lucide?.createIcons(); }

function hydrateProvider() {
  const providers = state.bootstrap.providers || []; hydrateSelect('#provider-id', providers, $('#provider-id')?.value || providers[0]?.id);
  const current = providers.find(item => item.id === $('#provider-id')?.value) || providers[0];
  if (!current) return;
  $('#provider-base-url').value = current.base_url || '';
  $('#provider-model-id').value = current.model_id || '';
  $('#provider-api-key').value = '';
  $('#provider-base-url').placeholder = current.id === 'openai'
    ? 'https://api.openai.com/v1 (optional)'
    : 'Provider API base URL';
  $('#provider-status').textContent = current.credential_configured ? '已配置安全凭据' : '尚未配置凭据';
}

async function providerAction(action) {
  const payload={provider:$('#provider-id').value,base_url:$('#provider-base-url').value.trim(),api_key:$('#provider-api-key').value.trim(),model_id:$('#provider-model-id').value.trim()};
  if(payload.provider==='openai' && /api\.example\.com/i.test(payload.base_url)) throw new Error('OpenAI 官方地址请留空或填写 https://api.openai.com/v1');
  if(payload.provider==='openai_compatible' && !payload.base_url) throw new Error('OpenAI 兼容接口必须填写服务商提供的 API 地址');
  if(action==='configure'){
    await api('/api/providers/configure',{method:'POST',body:JSON.stringify(payload)});
    await refresh();
    $('#provider-id').value=payload.provider; hydrateProvider();
    if(payload.model_id) applyProviderModelToSupervisor(payload.provider,payload.model_id,true);
    toast(payload.model_id?'Provider 已保存，所选模型已放入总控编辑器；保存模型 Profile 后正式生效':'Provider 已保存，明文密钥未写入数据库');
    return;
  }
  if(action==='test'){
    if(!payload.model_id) throw new Error('请先选择或填写要测试的模型 ID');
    const data=await api('/api/providers/test',{method:'POST',body:JSON.stringify(payload)});
    $('#provider-status').textContent=data.result.ok?`连通性测试通过：${data.result.model}`:'连通性测试失败';
    return;
  }
  const data=await api('/api/providers/models',{method:'POST',body:JSON.stringify(payload)});
  const options=$('#provider-model-options');
  if(options) options.innerHTML=data.models.map(model=>`<option value="${esc(model)}"></option>`).join('');
  $('#provider-status').textContent=`可用模型：${data.models.join('、')||'接口未返回模型'}`;
  if(data.models.length && !payload.model_id) $('#provider-model-id').value=data.models[0];
}

function applyProviderModelToSupervisor(provider=$('#provider-id').value,model=$('#provider-model-id').value.trim(),quiet=false) {
  if(!model) throw new Error('请先选择或填写模型 ID');
  if(/[,，]/.test(model)) throw new Error('模型 ID 的版本号必须使用英文句点，例如 qwen3.7-plus');
  $('#supervisor-provider').value=provider;
  $('#supervisor-model-id').value=model;
  $('#runtime-model').textContent=`${provider} / ${model}`;
  if(!quiet) toast('已应用到总控编辑器；点击“保存模型 Profile”后将设为任务默认模型');
}

async function saveCustomProfile() {
  const profileId=$('#profile-id').value.trim(); const name=$('#profile-name').value.trim(); const provider=$('#supervisor-provider').value; const model=$('#supervisor-model-id').value.trim();
  if(!profileId||!name||!model) throw new Error('请填写 Profile ID、名称和模型 ID');
  if(/[,，]/.test(model)) throw new Error('模型 ID 的版本号必须使用英文句点，例如 qwen3.7-plus');
  const baseProfile=state.bootstrap.model_profiles.find(item=>item.path===$('#automation-model-profile')?.value);
  const steps={}; $$('.route-row').forEach(row=>{const role=row.dataset.routeRole;const mode=row.querySelector('.route-mode').value;steps[role]=mode==='follow_supervisor'?{mode}:{provider:row.querySelector('.route-provider').value,model:row.querySelector('.route-model').value.trim()};});
  const invalidRoute=Object.values(steps).find(spec=>spec.model && /[,，]/.test(spec.model));
  if(invalidRoute) throw new Error('步骤模型 ID 的版本号必须使用英文句点，例如 qwen3.7-plus');
  const profile={schema_version:1,profile_id:profileId,name,version:'1.0.0',execution_mode:baseProfile?.execution_mode||'cloud_light',description:'客户端创建的自动化剪辑模型 Profile',supervisor:{provider,model},steps};
  const data=await api('/api/model-profiles',{method:'POST',body:JSON.stringify({profile})});
  await api('/api/settings',{method:'POST',body:JSON.stringify({default_model_profile:data.profile.path})});
  await refresh(); $('#automation-model-profile').value=data.profile.path; loadAutomationProfile();
  toast('模型 Profile 已保存并设为任务默认模型');
}

function openJobModal() { state.modalVideo = ''; $('#modal-video-name').textContent = '尚未选择素材'; $('#modal-video-path').textContent = '选择单个视频或包含视频的文件夹'; $('#manual-video-path').value = ''; $('#job-mode').value = 'production'; hydrateControls(); $('#job-modal').classList.add('open'); $('#job-modal').setAttribute('aria-hidden','false'); window.lucide?.createIcons(); }
function closeJobModal() { $('#job-modal').classList.remove('open'); $('#job-modal').setAttribute('aria-hidden','true'); }
function closePathPicker() { $('#path-modal').classList.remove('open'); $('#path-modal').setAttribute('aria-hidden','true'); state.pathPicker = null; }
function renderAgentSources() { const paths=state.agentVideos; $('#agent-video-name').textContent=paths.length?`已选择 ${paths.length} 个素材来源`:'尚未选择视频'; $('#agent-video-path').textContent=paths.length?paths.map(path=>path.split(/[\\/]/).pop()||path).join('、'):'可多选视频或读取素材文件夹'; }
function applyPickedPaths(paths) { const picker=state.pathPicker; if(!picker)return; if(picker.target!=='agent')return applyPickedPath(paths[0]); const merged=[...state.agentVideos,...paths]; state.agentVideos=[...new Map(merged.map(path=>[path.toLocaleLowerCase(),path])).values()]; renderAgentSources(); closePathPicker(); }
function applyPickedPath(path) { const picker = state.pathPicker; if (!picker) return; if (picker.target === 'agent') return applyPickedPaths([path]); if (picker.target === 'video') { state.modalVideo = path; $('#manual-video-path').value = path; $('#modal-video-name').textContent = path.split(/[\\/]/).pop() || path; $('#modal-video-path').textContent = picker.mode === 'folder' ? `${path}（将加入其中全部支持的视频）` : path; } else { $('#watch-path-label').textContent = path; $('#watch-path-label').dataset.path = path; $('#manual-watch-path').value = path; $('#watch-enabled').checked = true; } closePathPicker(); }
async function loadPath(path = '') { const picker = state.pathPicker; if (!picker) return; const data = await api('/api/browse', {method:'POST',body:JSON.stringify({mode:picker.mode,path})}); picker.current = data.current; picker.parent = data.parent; $('#path-current-input').value = data.current; $('#path-parent-btn').disabled = !data.parent; const confirm=$('#select-current-folder-btn'); confirm.style.display=(picker.mode==='folder'&&data.current)||picker.multi?'':'none'; confirm.textContent=picker.multi?`添加已选素材 (${picker.selected.size})`:'选择当前目录'; const rows = [...data.roots,...data.entries]; $('#path-list').innerHTML = rows.length ? rows.map((entry) => { const selected=picker.selected.has(entry.path.toLocaleLowerCase()); return `<button class="path-entry ${entry.kind} ${selected?'selected':''}" data-path="${esc(entry.path)}" data-kind="${entry.kind}"><i data-lucide="${selected?'check-square':entry.kind==='video'?'file-video-2':'folder'}"></i><span>${esc(entry.name)}</span></button>`; }).join('') : '<div class="path-empty">当前目录没有可选择的内容</div>'; window.lucide?.createIcons(); }
async function openPathPicker(mode, target, initial = '', multi = false) { state.pathPicker = {mode,target,current:'',parent:'',multi,selected:new Map()}; $('#path-modal-title').textContent = mode === 'video' ? (multi?'多选本地视频':'选择本地视频') : (target === 'watch' ? '选择监控目录' : '选择素材目录'); $('#path-picker-help').textContent = multi?'单击视频勾选，切换目录后仍保留已选项':(mode === 'video' ? '进入文件夹后单击视频完成选择' : '进入文件夹后点击“选择当前目录”'); $('#path-modal').classList.add('open'); $('#path-modal').setAttribute('aria-hidden','false'); await loadPath(initial); }
async function chooseVideo() { await openPathPicker('video','video',''); }
async function chooseFolder() { await openPathPicker('folder','video',''); }
async function createJob() { const videoPath = $('#manual-video-path').value.trim() || state.modalVideo; if (!videoPath) throw new Error('请选择视频或文件夹，或粘贴完整路径'); const settings = state.bootstrap.settings; const data = await api('/api/jobs', {method:'POST', body:JSON.stringify({video_path:videoPath, platform:$('#job-platform').value, mode:$('#job-mode').value, skill_path:$('#job-skill').value, model_profile_path:$('#job-model-profile').value, style_path:$('#job-style').value, manifest_path:settings.default_manifest})}); await refresh(); closeJobModal(); toast(data.count > 1 ? `已加入 ${data.count} 个视频任务` : '任务已进入队列'); }
async function saveSettings(watchOnly = false) { const manualWatch = $('#manual-watch-path')?.value.trim() || ''; const watchPath = manualWatch || $('#watch-path-label').dataset.path || ''; const payload = watchOnly ? {watch_enabled:$('#watch-enabled').checked,watch_path:watchPath,default_platform:$('#watch-platform').value,watch_mode:$('#watch-mode').value,default_skill:$('#watch-skill').value,default_style:$('#watch-style').value,default_model_profile:$('#watch-model-profile').value} : {default_platform:$('#default-platform').value,default_skill:$('#default-skill').value,default_model_profile:$('#default-model-profile').value,default_style:$('#default-style').value,default_manifest:$('#default-manifest').value,resume_incomplete_jobs:$('#resume-incomplete-jobs').checked}; const data = await api('/api/settings', {method:'POST', body:JSON.stringify(payload)}); state.bootstrap.settings = data.settings; hydrateControls(); renderModelRoles(); toast('设置已保存'); }

async function submitAgent() { const message=$('#agent-prompt').value.trim(); const skillPath=$('#agent-skill').value; if(!state.agentVideos.length) throw new Error('请先选择视频或素材文件夹'); const s=state.bootstrap.settings; $('#agent-submit-btn').disabled=true; try { const data=await api('/api/agent/submit',{method:'POST',body:JSON.stringify({message,video_paths:state.agentVideos,skill_path:skillPath,model_profile_path:$('#agent-model-profile').value,style_path:s.default_style,manifest_path:s.default_manifest,platform:s.default_platform,mode:$('#agent-mode').value})}); renderAgentSession(data.session); $('#agent-prompt').value=''; await refresh(); toast(state.agentVideos.length>1?'Agent 已展开素材并创建批量任务':'Agent 已制定计划并创建任务'); } finally { $('#agent-submit-btn').disabled=false; } }
async function clearRecentJobs() { if(!confirm('清除所有已完成、失败和已取消的最近任务？运行中与排队任务会保留。')) return; const data=await api('/api/queue/clear-recent',{method:'POST',body:'{}'}); await refresh({hydrateForms:false}); toast(data.cleared_count?`已清除 ${data.cleared_count} 条最近任务`:'没有可清除的已结束任务'); }
async function chooseWatch() { const initial = $('#manual-watch-path')?.value.trim() || state.bootstrap.settings.watch_path || ''; await openPathPicker('folder','watch',initial); }
async function actionJob(action, id) { if (action === 'report') { state.selectedReport = id; const [reportData,candidateData] = await Promise.all([api(`/api/jobs/${id}/report`),api(`/api/jobs/${id}/candidates`)]); renderReport(reportData.report, state.jobs.find((item) => item.id === id), candidateData.candidates); setTab('reports'); return; } if (action === 'checkpoints') { const data=await api(`/api/jobs/${id}/checkpoints`); const latest=data.checkpoints[0]; toast(latest?`检查点：${latest.name}`:'尚无检查点'); return; } if (action === 'log') { $('#log-job-select').value = id; state.selectedLog = id; setTab('logs'); await loadLog(); return; } const data = await api(`/api/jobs/${id}/${action}`, {method:'POST',body:'{}'}); if (action === 'retry') state.bootstrap.jobs.unshift(data.job); await refresh(); toast(action === 'cancel' ? '已请求停止任务' : action === 'recover' ? '已排队，仅恢复剪映编辑器' : action === 'retry-checkpoint' ? '已从检查点排队，只继续未完成步骤' : action === 'resume' ? '已继续原任务' : '已重新排队'); }
async function loadLog() { const id = $('#log-job-select')?.value || state.selectedLog; if (!id) { $('#log-content').textContent = '暂无日志'; return; } state.selectedLog = id; const data = await api(`/api/jobs/${id}/log`); $('#log-content').textContent = data.log || '暂无日志'; }
function renderReport(report, job, candidates=[]) { const target = $('#report-content'); if (!report && !candidates.length) { const detail = job?.error ? `<p>${esc(job.error)}</p>` : '<p>只有完成智能分析后才会生成候选和质量门禁报告。</p>'; target.innerHTML = `<div class="empty-state visible compact-empty"><div class="empty-icon"><i data-lucide="file-question"></i></div><h3>${job?.status === 'failed' ? '该任务在生成分析结果前已失败' : '该任务还没有分析结果'}</h3>${detail}</div>`; $('#gate-summary').innerHTML = `<span class="status-dot"></span>${job ? esc(statusLabel[job.status] || job.status) : '等待任务'}`; window.lucide?.createIcons(); return; } $('#gate-summary').innerHTML = `<span class="status-dot ${report?.passed ? 'ok' : ''}"></span>${report ? (report.passed ? '全部门禁通过' : '存在未通过门禁') : '候选分析已完成'}`; const gates=report?`<div class="report-grid">${report.gates.map((gate) => `<div class="report-gate ${gate.passed ? '' : 'failed'}"><i data-lucide="${gate.passed ? 'check-circle-2' : 'circle-x'}" class="gate-check"></i><div><strong>${esc(gate.gate)}</strong><small>${esc(gate.message)}</small></div></div>`).join('')}</div>`:''; const ranked=candidates.length?`<div class="candidate-heading"><div><strong>候选片段</strong><span>${candidates.length} 条已评分</span></div></div><div class="candidate-list">${candidates.slice(0,10).map(item=>`<div class="candidate-row"><b>#${esc(item.rank||'—')}</b><div><strong>${esc((item.categories||[]).join(' · ')||'候选片段')}</strong><p>${esc(item.text||'')}</p><small>${esc(item.selection_reason||'等待评分说明')}${item.risk_flags?.length?` · 风险：${esc(item.risk_flags.join('、'))}`:''}</small></div><div class="candidate-scores"><span>总分 <b>${Math.round(Number(item.content_score||0)*100)}</b></span><span>钩子 ${Math.round(Number(item.hook_score||0)*100)}</span><span>画面 ${Math.round(Number(item.visual_score||0)*100)}</span><span>字幕 ${item.subtitle_confidence==null?'—':Math.round(Number(item.subtitle_confidence)*100)}</span></div></div>`).join('')}</div>`:''; target.innerHTML = `<div class="report-meta"><strong>${esc(job?.video_path.split(/[\\/]/).pop() || '任务分析报告')}</strong><span>${report ? (report.passed ? '可进入正式目录' : '已留在失败目录') : '等待导出门禁'}</span></div>${gates}${ranked}${report?.recut_attempts?.length ? `<div class="recut-note"><i data-lucide="rotate-ccw"></i>已自动重剪 ${report.recut_attempts.length} 轮</div>` : ''}`; window.lucide?.createIcons(); }
async function renderLatestReport() { const selected = state.jobs.find((item) => item.id === state.selectedReport); const job = selected || state.jobs[0]; if (!job) return renderReport(null); state.selectedReport = job.id; const [reportData,candidateData]=await Promise.all([api(`/api/jobs/${job.id}/report`),api(`/api/jobs/${job.id}/candidates`)]); renderReport(reportData.report, job, candidateData.candidates); }

document.addEventListener('click', async (event) => {
  const chooseVideos=event.target.closest('#agent-choose-video-btn');
  const chooseFolder=event.target.closest('#agent-choose-folder-btn');
  const newSession=event.target.closest('#agent-new-btn');
  const multiEntry=state.pathPicker?.multi&&event.target.closest('.path-entry.video');
  const multiConfirm=state.pathPicker?.multi&&event.target.closest('#select-current-folder-btn');
  if(!chooseVideos&&!chooseFolder&&!newSession&&!multiEntry&&!multiConfirm)return;
  event.preventDefault(); event.stopImmediatePropagation();
  try {
    if(chooseVideos)return await openPathPicker('video','agent','',true);
    if(chooseFolder)return await openPathPicker('folder','agent','');
    if(newSession){state.agentVideos=[];renderAgentSources();$('#agent-prompt').value='';return;}
    if(multiEntry){const key=multiEntry.dataset.path.toLocaleLowerCase();if(state.pathPicker.selected.has(key))state.pathPicker.selected.delete(key);else state.pathPicker.selected.set(key,multiEntry.dataset.path);return await loadPath(state.pathPicker.current);}
    if(!state.pathPicker.selected.size)throw new Error('请至少勾选一个视频');
    applyPickedPaths([...state.pathPicker.selected.values()]);
  } catch(error) { toast(error.message); }
}, true);

document.addEventListener('click', async (event) => { const nav = event.target.closest('[data-tab]'); if (nav) return setTab(nav.dataset.tab); const jump = event.target.closest('[data-tab-jump]'); if (jump) return setTab(jump.dataset.tabJump); const skillCard=event.target.closest('[data-skill-path]'); if(skillCard) return showSkill(skillCard.dataset.skillPath); const useSkill=event.target.closest('[data-use-skill]'); if(useSkill){ setTab('agent'); $('#agent-skill').value=useSkill.dataset.useSkill; $('#agent-prompt').value=(state.bootstrap.skills.find(s=>s.path===useSkill.dataset.useSkill)?.command||'')+' '; $('#agent-prompt').focus(); return; } const suggestion=event.target.closest('[data-agent-prompt]'); if(suggestion){ $('#agent-prompt').value=suggestion.dataset.agentPrompt; $('#agent-prompt').focus(); return; } const action = event.target.closest('[data-action]'); if (action) { try { await actionJob(action.dataset.action, action.dataset.id); } catch (error) { toast(error.message); } return; } if(event.target.closest('#agent-choose-video-btn')){ try{ await openPathPicker('video','agent',''); }catch(error){toast(error.message);} } if(event.target.closest('#agent-submit-btn')){ try{await submitAgent();}catch(error){toast(error.message);} } if(event.target.closest('#agent-new-btn')){ state.agentVideo=''; $('#agent-video-name').textContent='尚未选择视频'; $('#agent-video-path').textContent='先选择一条本地素材'; $('#agent-prompt').value=''; } if (event.target.closest('#add-video-btn,#empty-add-btn')) openJobModal(); if (event.target.closest('#modal-choose-video-btn')) { try { await chooseVideo(); } catch (error) { toast(error.message); } } if (event.target.closest('#modal-choose-folder-btn')) { try { await chooseFolder(); } catch (error) { toast(error.message); } } const pathEntry = event.target.closest('.path-entry'); if (pathEntry) { try { if (pathEntry.dataset.kind === 'folder') await loadPath(pathEntry.dataset.path); else applyPickedPath(pathEntry.dataset.path); } catch (error) { toast(error.message); } } if (event.target.closest('#path-roots-btn')) { try { await loadPath(''); } catch (error) { toast(error.message); } } if (event.target.closest('#path-parent-btn')) { try { await loadPath(state.pathPicker?.parent || ''); } catch (error) { toast(error.message); } } if (event.target.closest('#select-current-folder-btn') && state.pathPicker?.current) applyPickedPath(state.pathPicker.current); if (event.target.closest('#close-path-modal-btn') || event.target.id === 'path-modal') closePathPicker(); if (event.target.closest('#submit-job-btn')) { try { await createJob(); } catch (error) { toast(error.message); } } if (event.target.closest('#close-modal-btn,#cancel-modal-btn') || event.target.id === 'job-modal') closeJobModal(); if (event.target.closest('#refresh-btn')) { try { await refresh(); toast('数据已刷新'); } catch (error) { toast(error.message); } } if (event.target.closest('#open-output-btn')) { try { await api('/api/open-path',{method:'POST',body:JSON.stringify({path:state.bootstrap.paths.official})}); } catch (error) { toast(error.message); } } if (event.target.closest('#choose-watch-btn')) { try { await chooseWatch(); } catch (error) { toast(error.message); } } if (event.target.closest('#save-watch-btn')) { try { await saveSettings(true); } catch (error) { toast(error.message); } } if (event.target.closest('#save-settings-btn')) { try { await saveSettings(false); } catch (error) { toast(error.message); } } if (event.target.closest('#recheck-btn')) { try { const data = await api('/api/environment'); state.bootstrap.environment = data; renderEnvironment(data); toast('预检已更新'); } catch (error) { toast(error.message); } } if (event.target.closest('#refresh-log-btn')) { try { await loadLog(); } catch (error) { toast(error.message); } } });
$('#default-model-profile')?.addEventListener('change', renderModelRoles);
$('#agent-model-profile')?.addEventListener('change', () => { const p=state.bootstrap.model_profiles.find(x=>x.path===$('#agent-model-profile').value); if(p) $('#runtime-model').textContent=`${p.supervisor.provider} / ${p.supervisor.model}`; });
$('#provider-id')?.addEventListener('change', hydrateProvider);
$('#automation-model-profile')?.addEventListener('change', loadAutomationProfile);
$('#path-current-input')?.addEventListener('keydown', async (event) => { if (event.key === 'Enter') { try { await loadPath(event.target.value.trim()); } catch (error) { toast(error.message); } } });
$('#log-job-select')?.addEventListener('change', loadLog);
document.addEventListener('click', async (event) => {
  try {
    if(event.target.closest('#queue-control-btn')) return await toggleQueue();
    if(event.target.closest('#clear-recent-btn')) return await clearRecentJobs();
    if (event.target.closest('#import-skill-folder-btn')) return await importSkill('skill_folder');
    if (event.target.closest('#import-skill-zip-btn')) return await importSkill('skill_zip');
    const toggle=event.target.closest('[data-skill-toggle]'); if(toggle) return await toggleSkill(toggle.dataset.skillToggle, toggle.dataset.enabled === '1');
    const remove=event.target.closest('[data-skill-delete]'); if(remove) return await deleteSkill(remove.dataset.skillDelete);
    const markdown=event.target.closest('[data-skill-markdown]'); if(markdown) return await showSkillMarkdown(markdown.dataset.skillMarkdown);
    if(event.target.closest('#provider-save-btn')) return await providerAction('configure');
    if(event.target.closest('#provider-test-btn')) return await providerAction('test');
    if(event.target.closest('#provider-models-btn')) return await providerAction('models');
    if(event.target.closest('#provider-apply-btn')) return applyProviderModelToSupervisor();
    if(event.target.closest('#profile-save-btn')) return await saveCustomProfile();
    if(event.target.closest('#save-global-agent-btn')) return await saveGlobalAgent();
    const runtimeChoice=event.target.closest('.runtime-choice'); if(runtimeChoice){ $$('.runtime-choice').forEach(item=>item.classList.remove('active')); runtimeChoice.classList.add('active'); }
  } catch (error) { toast(error.message); }
});
(async function init() { try { await refresh(); window.lucide?.createIcons(); setInterval(async () => { try { await refresh({hydrateForms:false}); } catch {} }, 5000); } catch (error) { toast(error.message); } })();
