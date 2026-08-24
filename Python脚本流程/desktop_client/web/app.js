const state = { bootstrap: null, token: '', jobs: [], activeTab: 'agent', selectedLog: '', selectedReport: '', modalVideo: '', agentVideos: [], referencePaths: [], selectedSkill: '', pathPicker: null, reviewGesture: null, planReview: null };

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
async function submitPairedReference() {
  const original = $('#paired-original-path')?.value.trim();
  const finished = $('#paired-finished-path')?.value.trim();
  if (!original || !finished) throw new Error('请填写原始素材和成功成片路径');
  const data = await api('/api/reference-pairs', {
    method: 'POST',
    body: JSON.stringify({
      original_path: original,
      finished_path: finished,
      skill_path: state.bootstrap.settings.default_skill,
    }),
  });
  $('#paired-status').textContent = '已加入自动配对分析，完成后会显示保留/删除语句统计';
  await refresh();
  setTab('reference');
  toast(`已加入 ${data.sample?.reference_id || '配对'} 学习任务`);
}
document.addEventListener('click', async (event) => {
  const decision = event.target.closest('[data-pair-decision]');
  if (!decision) return;
  event.preventDefault();
  try {
    await api(`/api/reference-pairs/${encodeURIComponent(decision.dataset.referenceId)}/review`, {
      method: 'POST',
      body: JSON.stringify({
        alignment_index: Number(decision.dataset.alignmentIndex),
        decision: decision.dataset.pairDecision,
      }),
    });
    await refresh();
    toast('已保存这条语句判断');
  } catch (error) { toast(error.message); }
});

document.addEventListener('click', async (event) => {
  const action = event.target.closest('[data-action="learn-success"]');
  if (!action) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  try {
    const data = await api(`/api/jobs/${action.dataset.id}/learn-success`, {method:'POST', body:'{}'});
    await refresh();
    setTab('reference');
    toast(data.already_queued ? '该任务已经在成功样本库中' : '已加入成功学习样本，完成后会影响后续选片');
  } catch (error) { toast(error.message); }
}, true);
document.addEventListener('click', async (event) => {
  if (!event.target.closest('#paired-add-btn')) return;
  try { await submitPairedReference(); } catch (error) { toast(error.message); }
});
document.addEventListener('click', async (event) => {
  const clear = event.target.closest('[data-paired-clear]');
  const chooseOriginalVideo = event.target.closest('#paired-original-video-btn');
  const chooseOriginalFolder = event.target.closest('#paired-original-folder-btn');
  const chooseFinishedVideo = event.target.closest('#paired-finished-video-btn');
  const chooseFinishedFolder = event.target.closest('#paired-finished-folder-btn');
  if (!clear && !chooseOriginalVideo && !chooseOriginalFolder && !chooseFinishedVideo && !chooseFinishedFolder) return;
  event.preventDefault();
  try {
    if (clear) {
      const input = clear.dataset.pairedClear === 'original' ? $('#paired-original-path') : $('#paired-finished-path');
      if (input) input.value = '';
      $('#paired-status').textContent = '已清空当前选择，学习经验不会受到影响';
      return;
    }
    const target = chooseOriginalVideo || chooseOriginalFolder ? 'paired-original' : 'paired-finished';
    const mode = chooseOriginalVideo || chooseFinishedVideo ? 'video' : 'folder';
    await openPathPicker(mode, target, '', false);
  } catch (error) { toast(error.message); }
});
const formatTime = (value) => value ? new Date(value).toLocaleString('zh-CN', {month:'numeric', day:'numeric', hour:'2-digit', minute:'2-digit'}) : '—';
const statusLabel = {queued:'排队中', running:'处理中', paused:'已暂停 · 等待手动继续', interrupted:'执行进程中断', recovery_pending:'成片已完成 · 等待恢复剪映', completed:'整条任务成功', failed:'任务失败', cancelling:'停止中', cancelled:'已取消'};
statusLabel.awaiting_review = '待确认整条剪辑方案';
const statusClass = (status) => ['recovery_pending','paused','interrupted','awaiting_review'].includes(status) ? 'running' : (['queued','running','completed','failed','cancelled'].includes(status) ? status : 'queued');
const nextActionLabel = {open_export_dialog:'正在打开导出界面', export_video:'准备导出', wait_for_export:'正在导出视频', recover_editor:'正在恢复剪映编辑器', quality_check:'正在质量复核', verify_output:'正在校验成片', complete_task:'正在完成任务', open_draft:'1–12 步完成 · 剪映草稿可检查 · 已跳过导出', draft_ready_for_review:'1–12 步完成 · 剪映草稿可检查 · 已跳过导出'};

function hydrateSelect(id, items, current, emptyLabel = '') {
  const node = $(id); if (!node) return;
  node.innerHTML = (emptyLabel ? `<option value="">${emptyLabel}</option>` : '') + items.map((item) => `<option value="${esc(item.path || item.id)}" data-id="${esc(item.id)}">${esc(item.name)}${item.version ? ` · v${esc(item.version)}` : ''}</option>`).join('');
  if (current) {
    const exact=items.find((item)=>(item.path||item.id)===current);
    const stem=String(current).split(/[\\/]/).pop().replace(/\.json$/i,'');
    const currentItem=exact||items.find((item)=>item.id===stem);
    node.value=currentItem?(currentItem.path||currentItem.id):current;
  }
}

function renderAgentStylePreview() {
  const select = $('#agent-style'); const target = $('#agent-style-preview');
  if (!select || !target || !state.bootstrap) return;
  const style = (state.bootstrap.styles || []).find((item) => item.path === select.value || item.id === select.value);
  if (!style) { target.innerHTML = '<span>请选择一个剪辑风格</span>'; return; }
  const colors = style.colors || {}; const preview = style.preview || {}; const tags = [];
  if (preview.target_seconds) tags.push(`目标 ${preview.target_seconds} 秒`);
  if (preview.transition_style === 'flash_black') tags.push(`${Number(preview.flash_black_duration_ms || 0) / 1000} 秒闪黑`);
  if (preview.mirror_on_source_change) tags.push('素材间交替镜像');
  if (preview.flower_text_enabled === false) tags.push('无花字');
  if (preview.sound_effects_enabled === true) tags.push('保留音效');
  const swatches = [colors.primary, colors.accent, colors.text].filter(Boolean).map((color) => `<i style="background:${esc(color)}" title="${esc(color)}"></i>`).join('');
  target.innerHTML = `<div class="style-preview-copy"><strong>${esc(style.name)}</strong><span>${esc(style.description || '使用该样式包的配色、字幕和包装规则')}</span></div><div class="style-preview-meta"><span class="style-swatches">${swatches}</span>${tags.map((tag) => `<b>${esc(tag)}</b>`).join('')}</div>`;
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
    const exportFinished = job.status === 'running' && job.media_export_status === 'completed' && job.editor_cleanup_status === 'completed';
    const draftOnlyFinished = job.status === 'completed' && job.media_export_status === 'skipped' && Number(job.last_completed_step || 0) === 12;
    const effectiveLabel = held ? '队列暂停中' : (draining ? '处理中 · 完成后暂停' : (draftOnlyFinished ? '视频处理完成 · 已跳过导出' : (exportFinished ? '导出完成 · 质量复核中' : (statusLabel[job.status] || job.status))));
    const effectiveClass = held ? 'queue-paused' : (draining ? 'queue-draining' : statusClass(job.status));
    const action = job.next_action || (job.mode === 'prepare' ? '预演任务' : '等待执行');
    const effectiveAction = held ? '等待启动队列' : (draining ? '当前任务安全完成后停止调度' : (nextActionLabel[action] || action));
    return `<tr class="${held ? 'queue-held-row' : (draining ? 'queue-draining-row' : '')}"><td><div class="job-title"><span class="file-icon"><i data-lucide="file-video-2"></i></span><div><strong title="${esc(job.video_path)}">${esc(job.video_path.split(/[\\/]/).pop())}</strong><small>${esc(job.id.slice(0,12))} · 步骤 ${esc(job.current_step ?? 0)} · ${esc(effectiveAction)}</small></div></div></td><td>${job.platform === 'macos' ? 'macOS' : 'Windows'}</td><td><span class="status-pill ${effectiveClass}"><i></i>${effectiveLabel}</span></td><td>${formatTime(job.created_at)}</td><td><div class="row-actions"><button class="row-action" data-action="checkpoints" data-id="${job.id}" title="查看检查点"><i data-lucide="save"></i></button><button class="row-action" data-action="report" data-id="${job.id}" title="查看质量报告"><i data-lucide="shield-check"></i></button><button class="row-action" data-action="log" data-id="${job.id}" title="查看日志"><i data-lucide="scroll-text"></i></button>${['paused','interrupted'].includes(job.status) ? `<button class="row-action" data-action="resume" data-id="${job.id}" title="继续原任务"><i data-lucide="play"></i></button>` : ''}${job.status === 'recovery_pending' ? `<button class="row-action" data-action="recover" data-id="${job.id}" title="仅恢复剪映编辑器"><i data-lucide="monitor-up"></i></button>` : ''}${job.status === 'failed' && Number(job.current_step || 0) > 0 ? `<button class="row-action" data-action="retry-checkpoint" data-id="${job.id}" title="从当前检查点恢复，不重跑已完成步骤"><i data-lucide="step-forward"></i></button>` : ''}${['failed','cancelled'].includes(job.status) ? `<button class="row-action" data-action="retry" data-id="${job.id}" title="新建任务并从头执行"><i data-lucide="rotate-ccw"></i></button>` : ''}${['queued','running'].includes(job.status) ? `<button class="row-action" data-action="cancel" data-id="${job.id}" title="停止任务"><i data-lucide="square"></i></button>` : ''}</div></td></tr>`;
  }).join('') : '';
  state.jobs.forEach((job, index) => {
    if (job.status !== 'awaiting_review') return;
    const actions = tbody.rows[index]?.querySelector('.row-actions');
    actions?.insertAdjacentHTML(
      'afterbegin',
      `<button class="row-action plan-review-action" data-action="plan-review" data-id="${esc(job.id)}" title="确认整条剪辑方案"><i data-lucide="list-checks"></i></button>`
    );
  });
  state.jobs.forEach((job, index) => {
    if (job.status !== 'completed') return;
    const actions = tbody.rows[index]?.querySelector('.row-actions');
    if (!actions || actions.querySelector('[data-action="learn-success"]')) return;
    actions.insertAdjacentHTML(
      'afterbegin',
      `<button class="row-action success-learning-action" data-action="learn-success" data-id="${esc(job.id)}" title="设为成功学习样本"><i data-lucide="brain-circuit"></i></button>`
    );
  });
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
  $('#model-role-grid').innerHTML = `<div><span>总控 Agent</span><strong>${esc(profile.supervisor.provider)} / ${esc(profile.supervisor.model)}</strong></div>` + Object.entries(labels).map(([role,label]) => { const spec=profile.steps[role]||{mode:'follow_supervisor'}; const resolved=profile.resolved_steps?.[role]||spec; const target=resolved.provider&&resolved.model?`${esc(resolved.provider)} / ${esc(resolved.model)}`:'—'; return `<div><span>${label}</span><strong>${target}${spec.mode === 'follow_supervisor' ? ' <small>(跟随总控)</small>' : ''}</strong></div>`; }).join('');
}

const routeLabels={asr_refine:'步骤3 · 音频校正',segment_classification:'步骤4 · 选片分类',vision_match:'步骤6 · 画面理解',subtitle_refine:'步骤7 · 字幕校正',quality_review:'质量复核'};
function ensureProfileActions() {
  const saveButton=$('#profile-save-btn'); if(!saveButton || $('#profile-actions')) return;
  const actions=document.createElement('div'); actions.id='profile-actions'; actions.className='provider-actions';
  saveButton.parentNode.insertBefore(actions,saveButton); actions.appendChild(saveButton);
  actions.insertAdjacentHTML('beforeend','<button class="primary-button compact" id="profile-save-default-btn">保存并设为默认</button><button class="secondary-button" id="profile-default-btn">设为默认</button><button class="danger-button" id="profile-delete-btn">删除当前 Profile</button>');
  actions.insertAdjacentHTML('afterend','<p id="profile-status" class="card-help"></p>');
}
function hydrateAgentModelSettings() {
  const settings=state.bootstrap.settings; const profiles=state.bootstrap.model_profiles||[]; const providers=state.bootstrap.providers||[];
  const selected=$('#automation-model-profile')?.value; const selectedPath=profiles.some(item=>item.path===selected)?selected:settings.default_model_profile;
  hydrateSelect('#automation-model-profile',profiles,selectedPath);
  hydrateSelect('#supervisor-provider',providers,$('#supervisor-provider')?.value||'dashscope');
  const runtimeId=settings.global_agent_runtime||'model_api';
  $('#agent-runtime-list').innerHTML=(state.bootstrap.agent_runtimes||[]).map(item=>`<label class="runtime-choice ${item.id===runtimeId?'active':''} ${item.available?'':'disabled'}"><input type="radio" name="agent-runtime" value="${esc(item.id)}" ${item.id===runtimeId?'checked':''} ${item.available?'':'disabled'}><div><strong>${esc(item.name)}</strong><small>${esc(item.detail)}</small></div><b>${item.available?'可用':'不可用'}</b></label>`).join('');
  $('#global-agent-intervention').value=settings.global_agent_enabled===false?'disabled':(settings.global_agent_intervention||'supervise');
  $('#global-agent-effort').value=settings.global_agent_reasoning_effort||'high';
  $('#resume-incomplete-jobs').checked=!!settings.resume_incomplete_jobs;
  ensureProfileActions();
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
  if (idLabel) idLabel.childNodes[0].textContent='Profile ID';
  if (nameLabel) nameLabel.childNodes[0].textContent='名称';
  idInput.placeholder=''; nameInput.placeholder='';
  const isDefault=profile.path===state.bootstrap.settings.default_model_profile;
  const defaultButton=$('#profile-default-btn'); const deleteButton=$('#profile-delete-btn'); const status=$('#profile-status');
  if(defaultButton){defaultButton.disabled=isDefault;defaultButton.textContent=isDefault?'当前默认':'设为默认';}
  if(deleteButton){deleteButton.disabled=!profile.deletable;deleteButton.title=profile.deletable?'删除用户创建的 Profile':'内置 Profile 可以修改，但不能删除';}
  const kind=profile.builtin?'内置 Profile，可直接修改并同步后端':(profile.overrides_builtin?'内置 Profile 的本地覆盖，可修改或删除':'用户 Profile，可修改或删除');
  if(status) status.textContent=`${isDefault?'当前默认 · ':''}${kind}；默认配置会在客户端重启后继续使用。`;
  idInput.value=profile.id; nameInput.value=profile.name; idInput.readOnly=true;
  button.textContent=profile.builtin?'保存内置 Profile 修改':'更新模型 Profile';
  button.title=profile.builtin?'保存会直接更新内置 Profile 文件与后端记录':'保存会更新当前自定义 Profile';
}
async function saveGlobalAgent() {
  const runtime=document.querySelector('input[name="agent-runtime"]:checked')?.value||'model_api'; const intervention=$('#global-agent-intervention').value;
  const payload={global_agent_enabled:intervention!=='disabled',global_agent_runtime:runtime,global_agent_intervention:intervention,global_agent_reasoning_effort:$('#global-agent-effort').value};
  const data=await api('/api/settings',{method:'POST',body:JSON.stringify(payload)}); state.bootstrap.settings=data.settings; hydrateAgentModelSettings(); toast('全局 Agent 设置已保存');
}

function renderAgentSession(session) {
  const messages = session?.messages || []; const target = $('#agent-messages'); if (!target || !messages.length) return;
  const decisions=(session.decisions||[]).map(item=>`<small>决策 · ${esc(item.action)}：${esc(item.reason)}${item.evidence?.failure_code?` · ${esc(item.evidence.failure_code)}`:''}</small>`).join('');
  const spec = messages.find(item => item.metadata?.plan?.edit_spec)?.metadata?.plan?.edit_spec;
  const specSummary = spec ? `<small>需求规范 · 保留 ${esc((spec.intent?.must_preserve || []).join('、'))} · 排除 ${esc((spec.intent?.must_avoid || []).join('、'))} · 边界 ${esc(spec.boundaries?.start || '—')} → ${esc(spec.boundaries?.end || '—')}</small>` : '';
  target.innerHTML = messages.map((item) => `<div class="chat-message ${esc(item.role)}"><span>${item.role === 'user' ? '你' : 'Agent'}</span><div>${esc(item.content)}</div>${item.metadata?.skill ? `<small>参考 ${esc(item.metadata.skill)}</small>` : ''}</div>`).join('') + `<div class="agent-run-card"><div><span class="live-badge"><i></i>${session.status === 'executing' ? '执行中' : esc(session.status)}</span><strong>可追溯任务</strong><p>当前状态和 Agent 决策已持久化。</p>${specSummary}${decisions}</div><button class="text-button" data-tab-jump="queue">查看任务 <i data-lucide="arrow-right"></i></button></div>`;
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
  const skill = state.bootstrap.skills.find((item) => item.path === job.skill_path || item.id === job.skill_id); const style = state.bootstrap.styles.find((item) => item.path === job.style_path); const profile = job.model_snapshot || state.bootstrap.model_profiles.find((item) => item.path === job.model_profile_path || item.id === job.model_profile_id);
  $('#snapshot-skill').textContent = skill?.name || job.skill_id || '—'; $('#snapshot-model').textContent = profile ? `${profile.supervisor.provider} / ${profile.supervisor.model}` : (job.model_profile_id || '—'); $('#snapshot-style').textContent = style?.name || '已锁定快照'; $('#snapshot-platform').textContent = job.platform === 'macos' ? 'macOS' : 'Windows';
}

function setTab(tab) { state.activeTab = tab; $$('.nav-item').forEach((item) => item.classList.toggle('active', item.dataset.tab === tab)); $$('.tab-panel').forEach((panel) => panel.classList.toggle('active', panel.id === `${tab}-tab`)); const titles = {agent:'Agent',skills:'Skills',queue:'任务队列',watch:'监控目录',reports:'质量报告',models:'Agent / 模型设置',settings:'运行设置',logs:'运行日志'}; $('#page-title').textContent = titles[tab] || 'Agent'; if (tab === 'reports') renderLatestReport(); if (tab === 'logs') loadLog(); }

async function refresh({hydrateForms = true} = {}) {
  const data = await api('/api/bootstrap');
  state.bootstrap = data; state.token = data.token; state.jobs = data.jobs; renderReferenceSamples(data.reference_samples);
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

function hydrateReviewPolicy() {
  const policy = state.bootstrap.review_policy || state.bootstrap.settings.review_policy || {};
  if (!$('#review-policy-mode')) return;
  $('#review-policy-mode').value = policy.mode || 'calibration';
  $('#review-max-auto-share').value = Math.round(Number(policy.max_auto_share || 0) * 100);
  $('#review-audit-rate').value = Math.round(Number(policy.audit_sample_rate ?? 1) * 100);
  $('#review-auto-threshold').value = Number(policy.auto_continue_threshold || 0.92).toFixed(2);
  $('#review-min-samples').value = Number(policy.min_feedback_samples || 30);
  $('#review-policy-status').textContent = policy.mode === 'calibration'
    ? '当前为全量人工审核；自动放量关闭。'
    : `新任务使用 ${policy.mode}；最多自动放量 ${Math.round(Number(policy.max_auto_share || 0) * 100)}%，抽检 ${Math.round(Number(policy.audit_sample_rate || 0) * 100)}%。`;
}

function hydrateControls() {
  const settings = state.bootstrap.settings; const platforms = [{id:'windows',name:'Windows · 剪映专业版'},{id:'macos',name:'macOS · CapCut/剪映'}]; const enabledSkills=(state.bootstrap.skills||[]).filter((item)=>item.enabled);
  hydrateSelect('#default-platform', platforms, settings.default_platform); hydrateSelect('#watch-platform', platforms, settings.default_platform); hydrateSelect('#job-platform', platforms, settings.default_platform); hydrateSelect('#default-skill', enabledSkills, settings.default_skill); hydrateSelect('#watch-skill', enabledSkills, settings.default_skill); hydrateSelect('#job-skill', enabledSkills, settings.default_skill); hydrateSelect('#agent-skill', enabledSkills, settings.default_skill); hydrateSelect('#default-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#watch-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#job-style', state.bootstrap.styles, settings.default_style); hydrateSelect('#agent-style', state.bootstrap.styles, $('#agent-style')?.value || settings.default_style); hydrateSelect('#default-manifest', state.bootstrap.manifests, settings.default_manifest); hydrateSelect('#default-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#watch-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#job-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); hydrateSelect('#agent-model-profile', state.bootstrap.model_profiles, settings.default_model_profile); $('#watch-mode').value = settings.watch_mode || 'production'; $('#watch-enabled').checked = !!settings.watch_enabled; $('#watch-path-label').textContent = settings.watch_path || '尚未选择目录'; $('#watch-path-label').dataset.path = settings.watch_path || ''; if ($('#manual-watch-path') && document.activeElement !== $('#manual-watch-path')) $('#manual-watch-path').value = settings.watch_path || ''; $('#platform-name').textContent = state.bootstrap.app.platform === 'macos' ? 'macOS' : 'Windows'; $('#platform-mode').textContent = state.bootstrap.app.platform === 'macos' ? 'CapCut 辅助功能适配' : '本地剪映适配'; $('#platform-icon').innerHTML = `<i data-lucide="${state.bootstrap.app.platform === 'macos' ? 'apple' : 'monitor'}"></i>`; hydrateReviewPolicy(); renderAgentStylePreview(); window.lucide?.createIcons(); }

function hydrateProvider() {
  const providers = state.bootstrap.providers || [];
  const selectedProvider = $('#provider-id')?.value;
  const preferredProvider = providers.some((item) => item.id === selectedProvider)
    ? selectedProvider
    : (state.bootstrap.settings.default_provider || providers[0]?.id);
  hydrateSelect('#provider-id', providers, preferredProvider);
  const current = providers.find(item => item.id === $('#provider-id')?.value) || providers[0];
  if (!current) return;
  const providerChanged = state.providerHydratedId !== current.id; state.providerHydratedId = current.id;
  $('#provider-base-url').value = current.base_url || '';
  $('#provider-api-key').value = '';
  $('#provider-base-url').placeholder = current.id === 'openai'
    ? 'https://api.openai.com/v1 (optional)'
    : current.id === 'deepseek' ? 'https://api.deepseek.com' : 'Provider API base URL';
  if (providerChanged || !$('#provider-model-id').value.trim()) $('#provider-model-id').value = current.default_model || '';
  $('#provider-status').textContent = current.credential_configured ? '已配置安全凭据' : '尚未配置凭据';
}

async function providerAction(action) {
  const payload={provider:$('#provider-id').value,base_url:$('#provider-base-url').value.trim(),api_key:$('#provider-api-key').value.trim(),model_id:$('#provider-model-id').value.trim()};
  if(payload.provider==='openai' && /api\.example\.com/i.test(payload.base_url)) throw new Error('OpenAI 官方地址请留空或填写 https://api.openai.com/v1');
  if(payload.provider==='openai_compatible' && !payload.base_url) throw new Error('OpenAI 兼容接口必须填写服务商提供的 API 地址');
  if(action==='configure'){ await api('/api/providers/configure',{method:'POST',body:JSON.stringify(payload)}); await refresh(); toast('Provider 已保存，明文密钥未写入数据库'); return; }
  if(action==='test'){ const data=await api('/api/providers/test',{method:'POST',body:JSON.stringify(payload)}); $('#provider-status').textContent=data.result.ok?'连通性测试通过':'连通性测试失败'; return; }
  const data=await api('/api/providers/models',{method:'POST',body:JSON.stringify(payload)}); $('#provider-status').textContent=`可用模型：${data.models.join('、')||'接口未返回模型'}`; if(data.models.length) $('#provider-model-id').value=data.models[0];
}

async function saveCustomProfile(setAsDefault=false) {
  const profileId=$('#profile-id').value.trim(); const name=$('#profile-name').value.trim(); const provider=$('#supervisor-provider').value; const model=$('#supervisor-model-id').value.trim();
  if(!profileId||!name||!model) throw new Error('请填写 Profile ID、名称和模型 ID');
  const steps={}; $$('.route-row').forEach(row=>{const role=row.dataset.routeRole;const mode=row.querySelector('.route-mode').value;steps[role]=mode==='follow_supervisor'?{mode}:{provider:row.querySelector('.route-provider').value,model:row.querySelector('.route-model').value.trim()};});
  const selected=state.bootstrap.model_profiles.find(item=>item.path===$('#automation-model-profile').value);
  const profile={schema_version:1,profile_id:profileId,name,version:selected?.version||'1.0.0',description:selected?.description||'客户端创建的自动化剪辑模型 Profile',supervisor:{provider,model},steps};
  const data=await api('/api/model-profiles',{method:'POST',body:JSON.stringify({profile,path:selected?.path||''})});
  if(setAsDefault) await api('/api/settings',{method:'POST',body:JSON.stringify({default_model_profile:data.profile.path})});
  await refresh(); $('#automation-model-profile').value=data.profile.path; loadAutomationProfile();
  const synced=data.profile.synced_tasks?.updated||0;
  toast(`${setAsDefault?'模型 Profile 已保存并设为默认':'模型 Profile 已保存并选中'}${synced?`，已同步 ${synced} 个未启动任务`:''}`);
}

async function setDefaultAutomationProfile() {
  const path=$('#automation-model-profile').value;
  await api('/api/settings',{method:'POST',body:JSON.stringify({default_model_profile:path})});
  await refresh(); $('#automation-model-profile').value=path; loadAutomationProfile(); toast('默认模型 Profile 已保存，下次打开仍会使用');
}

async function deleteAutomationProfile() {
  const profile=state.bootstrap.model_profiles.find(item=>item.path===$('#automation-model-profile').value);
  if(!profile) throw new Error('请选择要删除的模型 Profile');
  if(!profile.deletable) throw new Error('内置模型 Profile 不能删除');
  const message=profile.overrides_builtin?`删除“${profile.name}”的本地修改并恢复内置基线？历史任务中的配置快照不会受影响。`:`删除自定义 Profile“${profile.name}”？历史任务中的配置快照不会受影响。`;
  if(!confirm(message)) return;
  const data=await api('/api/model-profiles/delete',{method:'POST',body:JSON.stringify({path:profile.path})});
  await refresh(); $('#automation-model-profile').value=state.bootstrap.settings.default_model_profile; loadAutomationProfile(); toast(data.restored_profile?'本地修改已删除，已恢复内置 Profile':'自定义 Profile 已删除，后端记录已同步');
}

function openJobModal() { state.modalVideo = ''; $('#modal-video-name').textContent = '尚未选择素材'; $('#modal-video-path').textContent = '选择单个视频或包含视频的文件夹'; $('#manual-video-path').value = ''; $('#job-mode').value = 'production'; hydrateControls(); $('#job-modal').classList.add('open'); $('#job-modal').setAttribute('aria-hidden','false'); window.lucide?.createIcons(); }
function closeJobModal() { $('#job-modal').classList.remove('open'); $('#job-modal').setAttribute('aria-hidden','true'); }
function closePathPicker() { $('#path-modal').classList.remove('open'); $('#path-modal').setAttribute('aria-hidden','true'); state.pathPicker = null; }
function renderAgentSources() {
  const paths = state.agentVideos;
  $('#agent-video-name').textContent = paths.length ? `已选择 ${paths.length} 个素材来源` : '尚未选择视频';
  $('#agent-video-path').textContent = paths.length ? '可移除不需要的素材，再执行任务' : '可多选视频或读取素材文件夹';
  const list = $('#agent-video-list');
  if (list) {
    list.innerHTML = paths.map((path) => {
      const name = path.split(/[\\/]/).pop() || path;
      return `<span class="agent-video-item" title="${esc(path)}"><span>${esc(name)}</span><button type="button" class="agent-video-remove" data-remove-agent-video="${esc(path)}" title="移除 ${esc(name)}" aria-label="移除 ${esc(name)}"><i data-lucide="x"></i></button></span>`;
    }).join('');
  }
  const clear = $('#agent-clear-videos-btn');
  if (clear) clear.hidden = !paths.length;
  window.lucide?.createIcons();
}
function removeAgentVideo(path) {
  const key = String(path || '').toLocaleLowerCase();
  state.agentVideos = state.agentVideos.filter((item) => item.toLocaleLowerCase() !== key);
  renderAgentSources();
}
function applyPickedPaths(paths) { const picker=state.pathPicker; if(!picker)return; if(picker.target!=='agent')return applyPickedPath(paths[0]); const merged=[...state.agentVideos,...paths]; state.agentVideos=[...new Map(merged.map(path=>[path.toLocaleLowerCase(),path])).values()]; renderAgentSources(); closePathPicker(); }
function applyPickedPath(path) { const picker = state.pathPicker; if (!picker) return; if (picker.target === 'agent') return applyPickedPaths([path]); if (picker.target === 'video') { state.modalVideo = path; $('#manual-video-path').value = path; $('#modal-video-name').textContent = path.split(/[\\/]/).pop() || path; $('#modal-video-path').textContent = picker.mode === 'folder' ? `${path}（将加入其中全部支持的视频）` : path; } else { $('#watch-path-label').textContent = path; $('#watch-path-label').dataset.path = path; $('#manual-watch-path').value = path; $('#watch-enabled').checked = true; } closePathPicker(); }
async function loadPath(path = '') { const picker = state.pathPicker; if (!picker) return; const data = await api('/api/browse', {method:'POST',body:JSON.stringify({mode:picker.mode,path})}); picker.current = data.current; picker.parent = data.parent; $('#path-current-input').value = data.current; $('#path-parent-btn').disabled = !data.parent; const confirm=$('#select-current-folder-btn'); confirm.style.display=(picker.mode==='folder'&&data.current)||picker.multi?'':'none'; confirm.textContent=picker.multi?`添加已选素材 (${picker.selected.size})`:'选择当前目录'; const rows = [...data.roots,...data.entries]; $('#path-list').innerHTML = rows.length ? rows.map((entry) => { const selected=picker.selected.has(entry.path.toLocaleLowerCase()); return `<button class="path-entry ${entry.kind} ${selected?'selected':''}" data-path="${esc(entry.path)}" data-kind="${entry.kind}"><i data-lucide="${selected?'check-square':entry.kind==='video'?'file-video-2':'folder'}"></i><span>${esc(entry.name)}</span></button>`; }).join('') : '<div class="path-empty">当前目录没有可选择的内容</div>'; window.lucide?.createIcons(); }
async function openPathPicker(mode, target, initial = '', multi = false) { state.pathPicker = {mode,target,current:'',parent:'',multi,selected:new Map()}; $('#path-modal-title').textContent = mode === 'video' ? (multi?'多选本地视频':'选择本地视频') : (target === 'watch' ? '选择监控目录' : '选择素材目录'); $('#path-picker-help').textContent = multi?'单击视频勾选，切换目录后仍保留已选项':(mode === 'video' ? '进入文件夹后单击视频完成选择' : '进入文件夹后点击“选择当前目录”'); $('#path-modal').classList.add('open'); $('#path-modal').setAttribute('aria-hidden','false'); await loadPath(initial); }
async function chooseVideo() { await openPathPicker('video','video',''); }
async function chooseFolder() { await openPathPicker('folder','video',''); }
async function createJob() { const videoPath = $('#manual-video-path').value.trim() || state.modalVideo; if (!videoPath) throw new Error('请选择视频或文件夹，或粘贴完整路径'); const settings = state.bootstrap.settings; const data = await api('/api/jobs', {method:'POST', body:JSON.stringify({video_path:videoPath, platform:$('#job-platform').value, mode:$('#job-mode').value, skill_path:$('#job-skill').value, model_profile_path:$('#job-model-profile').value, style_path:$('#job-style').value, manifest_path:settings.default_manifest})}); await refresh(); closeJobModal(); toast(data.count > 1 ? `已加入 ${data.count} 个视频任务` : '任务已进入队列'); }
async function saveSettings(watchOnly = false) { const manualWatch = $('#manual-watch-path')?.value.trim() || ''; const watchPath = manualWatch || $('#watch-path-label').dataset.path || ''; const payload = watchOnly ? {watch_enabled:$('#watch-enabled').checked,watch_path:watchPath,default_platform:$('#watch-platform').value,watch_mode:$('#watch-mode').value,default_skill:$('#watch-skill').value,default_style:$('#watch-style').value,default_model_profile:$('#watch-model-profile').value} : {default_platform:$('#default-platform').value,default_skill:$('#default-skill').value,default_model_profile:$('#default-model-profile').value,default_style:$('#default-style').value,default_manifest:$('#default-manifest').value,resume_incomplete_jobs:$('#resume-incomplete-jobs').checked}; const data = await api('/api/settings', {method:'POST', body:JSON.stringify(payload)}); state.bootstrap.settings = data.settings; hydrateControls(); renderModelRoles(); toast('设置已保存'); }

async function saveReviewPolicy() {
  const payload = {
    ...(state.bootstrap.review_policy || {}),
    mode: $('#review-policy-mode').value,
    max_auto_share: Number($('#review-max-auto-share').value || 0) / 100,
    audit_sample_rate: Number($('#review-audit-rate').value || 0) / 100,
    auto_continue_threshold: Number($('#review-auto-threshold').value || 0.92),
    min_feedback_samples: Number($('#review-min-samples').value || 0),
  };
  const data = await api('/api/review-policy', {method:'POST', body:JSON.stringify(payload)});
  state.bootstrap.review_policy = data.review_policy;
  state.bootstrap.settings.review_policy = data.review_policy;
  hydrateReviewPolicy();
  toast('审核策略已保存，仅作用于新任务');
}

async function rollbackReviewPolicy() {
  if (!confirm('立即让后续新任务全部恢复人工审核？正在运行和已完成任务不会被修改。')) return;
  const data = await api('/api/review-policy/rollback', {method:'POST', body:'{}'});
  state.bootstrap.review_policy = data.review_policy;
  state.bootstrap.settings.review_policy = data.review_policy;
  hydrateReviewPolicy();
  toast('已回到全量人工审核');
}

async function submitAgent() { const message=$('#agent-prompt').value.trim(); const skillPath=$('#agent-skill').value; if(!state.agentVideos.length) throw new Error('请先选择视频或素材文件夹'); const s=state.bootstrap.settings; const stylePath=$('#agent-style')?.value || s.default_style; $('#agent-submit-btn').disabled=true; try { const data=await api('/api/agent/submit',{method:'POST',body:JSON.stringify({message,video_paths:state.agentVideos,skill_path:skillPath,model_profile_path:$('#agent-model-profile').value,style_path:stylePath,manifest_path:s.default_manifest,platform:s.default_platform,mode:$('#agent-mode').value})}); renderAgentSession(data.session); $('#agent-prompt').value=''; await refresh(); toast(state.agentVideos.length>1?'Agent 已展开素材并创建批量任务':'Agent 已制定计划并创建任务'); } finally { $('#agent-submit-btn').disabled=false; } }
async function clearRecentJobs() { if(!confirm('清除所有已完成、失败和已取消的最近任务？运行中与排队任务会保留。')) return; const data=await api('/api/queue/clear-recent',{method:'POST',body:'{}'}); await refresh({hydrateForms:false}); toast(data.cleared_count?`已清除 ${data.cleared_count} 条最近任务`:'没有可清除的已结束任务'); }
async function chooseWatch() { const initial = $('#manual-watch-path')?.value.trim() || state.bootstrap.settings.watch_path || ''; await openPathPicker('folder','watch',initial); }
function planReviewDuration() {
  return (state.planReview?.items || []).filter((item) => item.enabled !== false)
    .reduce((sum, item) => sum + Number(item.src_end_ms) - Number(item.src_start_ms), 0);
}
function planReviewVisualSequence(item) {
  if (Array.isArray(item.visual_sequence) && item.visual_sequence.length) return item.visual_sequence;
  const legacy = Array.isArray(item.visual_options) ? item.visual_options : [];
  const slots = legacy.map((option) => option.visual_slot_index);
  return legacy.length > 1 && slots.every((value) => value != null) && new Set(slots).size === slots.length ? legacy : [];
}
function updatePlanReviewApprovalState() {
  const button = $('#approve-plan-review-btn');
  const shortWrap = $('#plan-review-short-wrap');
  if (!button || !shortWrap) return;
  const seconds = planReviewDuration() / 1000;
  const blocked = seconds < 8 || seconds > 60;
  button.disabled = blocked;
  button.innerHTML = blocked
    ? '<i data-lucide="circle-alert"></i>请将时长调整到 8–60 秒'
    : '<i data-lucide="lock-keyhole"></i>确认并继续流水线';
  window.lucide?.createIcons();
}
function renderPlanReview() {
  if (!state.planReview) return;
  const {plan, items} = state.planReview;
  const decision = plan.product_match?.decision || 'REVIEW';
  $('#plan-review-product-status').textContent = `商品匹配：${decision} · ${plan.product_match?.output_mode || '未标注模式'}`;
  $('#plan-review-list').innerHTML = items.map((item, index) => {
    const locked = !!(item.human_preserved || item.segment?.human_preserved);
    const supplement = !!item.review_only_candidate;
    const reviewReasons = Array.isArray(item.review_reason) ? item.review_reason.join('、') : String(item.review_reason || '模型对该补片段的字幕或语义把握不足');
    const visualOptions = item.visual_options || [];
    const visualSequence = planReviewVisualSequence(item);
    const sequence = visualSequence.length ? `<div class="plan-review-visual-sequence"><strong>成片画面序列（按顺序使用，片段间自动加转场）</strong><small>候选不合适时可直接输入原视频时间；时间精确到毫秒，避免四舍五入后比画面槽位短几毫秒。</small>${visualSequence.map((option, visualIndex) => { const range=option.source_range_ms || [0,0]; const options=option.visual_options || [option]; const selectedIndex=Number(option.selected_visual_index || 0); const choices=options.length > 1 ? `<label>替换商品画面<select data-plan-sequence-visual="${visualIndex}">${options.map((candidate, candidateIndex) => { const candidateRange=candidate.source_range_ms || [0,0]; return `<option value="${candidateIndex}" ${candidateIndex === selectedIndex ? 'selected' : ''}>方案 ${candidateIndex + 1} · ${(Number(candidateRange[0]) / 1000).toFixed(3)}–${(Number(candidateRange[1]) / 1000).toFixed(3)} 秒 · ${candidate.product_identity_decision === 'pass' ? 'PASS' : 'WARN'}</option>`; }).join('')}</select></label>` : '<span class="plan-review-visual-note">暂无同商品备选</span>'; return `<div class="plan-review-visual-row"><span><b>画面 ${visualIndex + 1}</b> · 当前 ${(Number(range[0]) / 1000).toFixed(3)}–${(Number(range[1]) / 1000).toFixed(3)} 秒</span>${choices}<label>画面开始（可自定义）<input data-plan-sequence-start type="number" step="0.001" min="0" max="${(Number(plan.source_duration_ms || 86400000) / 1000).toFixed(3)}" value="${(Number(range[0]) / 1000).toFixed(3)}"></label><label>画面结束<input data-plan-sequence-end type="number" step="0.001" min="0" max="${(Number(plan.source_duration_ms || 86400000) / 1000).toFixed(3)}" value="${(Number(range[1]) / 1000).toFixed(3)}"></label></div>`; }).join('')}</div>` : '';
    const visuals = !visualSequence.length && visualOptions.length > 1 ? `<label>可替换画面<select data-plan-visual>${visualOptions.map((option, visualIndex) => `<option value="${visualIndex}" ${visualIndex === Number(item.selected_visual_index || 0) ? 'selected' : ''}>画面方案 ${visualIndex + 1} · 原视频 ${(Number(option.source_range_ms?.[0] || 0) / 1000).toFixed(2)}s</option>`).join('')}</select></label>` : '';
    const title = supplement ? '待确认补片段' : (locked ? '已锁定片段' : '成片语音段');
    const badge = supplement ? `<span class="plan-review-candidate-badge">模型不确定 · ${esc(reviewReasons)}</span>` : (locked ? '<span class="plan-review-candidate-badge">人工已锁定，不会被补选替换</span>' : '');
    const supplementNote = supplement ? '<small class="plan-review-supplement-note">这是新补选候选，默认不加入。勾选“加入补选”并确认后，步骤 6 会为它重新匹配画面。</small>' : '';
    const toggleLabel = supplement ? '加入补选' : (locked ? '锁定保留' : '保留');
    const visualNote = supplement && !visualSequence.length ? '<div class="plan-review-visual-note">画面尚未匹配：确认加入后由步骤 6 自动匹配</div>' : '';
    return `<article class="plan-review-item ${supplement ? 'review-only-supplement' : ''}" data-plan-item="${esc(item.item_id)}"><div class="plan-review-item-head"><label class="plan-review-toggle"><input type="checkbox" data-plan-enabled ${item.enabled !== false || locked ? 'checked' : ''} ${locked ? 'disabled' : ''}>${toggleLabel}</label><strong>${title} ${index + 1} · ${esc(item.category || item.category_id || '语音单元')}</strong>${badge}<div><button type="button" class="row-action" data-plan-move="up" ${index === 0 ? 'disabled' : ''}><i data-lucide="arrow-up"></i></button><button type="button" class="row-action" data-plan-move="down" ${index === items.length - 1 ? 'disabled' : ''}><i data-lucide="arrow-down"></i></button></div></div>${supplementNote}<p>${esc(item.text || '（无转写文本）')}</p><label class="plan-review-subtitle"><span>字幕最终文字（每行一条字幕，可直接修正错字和断句）</span><textarea data-plan-subtitle rows="2" maxlength="500">${esc(item.subtitle_text || item.text || '')}</textarea><small>只修正听错/错字和断句，不新增视频中没有的内容；确认后会从步骤 4 重新同步到步骤 7～12。</small></label><div class="plan-review-fields"><label>原视频开始（秒）<input data-plan-start type="number" step="0.001" min="${(Number(item.original_src_start_ms) / 1000).toFixed(3)}" max="${(Number(item.original_src_end_ms) / 1000).toFixed(3)}" value="${(Number(item.src_start_ms) / 1000).toFixed(3)}"></label><label>原视频结束（秒）<input data-plan-end type="number" step="0.001" min="${(Number(item.original_src_start_ms) / 1000).toFixed(3)}" max="${(Number(item.original_src_end_ms) / 1000).toFixed(3)}" value="${(Number(item.src_end_ms) / 1000).toFixed(3)}"></label>${visuals}</div>${visualNote}${sequence}</article>`;
  }).join('');
  const seconds = planReviewDuration() / 1000;
  const allUsefulAudio = plan.duration_mode === 'all_useful_audio';
  $('#plan-review-duration').textContent = allUsefulAudio
    ? `当前拼接全部有效音频 ${seconds.toFixed(2)} 秒 · 已突破 10–16 秒目标区间，需人工确认`
    : `当前有效音频 ${seconds.toFixed(2)} 秒 · 最低 8 秒，目标 10–16 秒，上限 60 秒`;
  $('#plan-review-short-wrap').hidden = seconds >= 8;
  updatePlanReviewApprovalState();
  window.lucide?.createIcons();
}
async function openPlanReview(jobId) {
  const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/review-plan`);
  state.planReview = {jobId, plan:data.plan, items:data.plan.items.map((item) => ({...item}))};
  if ($('#plan-review-accept-short')) $('#plan-review-accept-short').checked = false;
  const video = $('#plan-review-video');
  if (video) video.src = `/api/jobs/${encodeURIComponent(jobId)}/source`;
  renderPlanReview();
  $('#plan-review-modal').classList.add('open');
  $('#plan-review-modal').setAttribute('aria-hidden', 'false');
}
function closePlanReview() {
  $('#plan-review-modal')?.classList.remove('open');
  $('#plan-review-modal')?.setAttribute('aria-hidden', 'true');
  $('#plan-review-video')?.pause();
  state.planReview = null;
}
function syncPlanReviewInputs() {
  if (!state.planReview) return;
  $$('#plan-review-list [data-plan-item]').forEach((row) => {
    const item = state.planReview.items.find((candidate) => candidate.item_id === row.dataset.planItem);
    if (!item) return;
    const locked = !!(item.human_preserved || item.segment?.human_preserved);
    item.enabled = locked ? true : !!row.querySelector('[data-plan-enabled]')?.checked;
    item.subtitle_text = row.querySelector('[data-plan-subtitle]')?.value || item.subtitle_text || item.text || '';
    item.subtitle_breaks = item.subtitle_text.split(/\r?\n/).map((value) => value.trim()).filter(Boolean);
    item.src_start_ms = Math.round(Number(row.querySelector('[data-plan-start]')?.value || 0) * 1000);
    item.src_end_ms = Math.round(Number(row.querySelector('[data-plan-end]')?.value || 0) * 1000);
    item.selected_visual_index = Number(row.querySelector('[data-plan-visual]')?.value || 0);
    const sequence = planReviewVisualSequence(item);
    if (sequence.length) {
      item.selected_visual_indices = [...row.querySelectorAll('[data-plan-sequence-visual]')].map((select) => Number(select.value || 0));
      item.human_visual_overrides = [];
      // Candidate ranges are millisecond-precise. Treat only a meaningful
      // deviation as a manual override; a display round-trip must not turn a
      // verified replacement into a too-short human range.
      const roundingToleranceMs = 15;
      sequence.forEach((visual, index) => {
        const start = row.querySelectorAll('[data-plan-sequence-start]')[index];
        const end = row.querySelectorAll('[data-plan-sequence-end]')[index];
        if (start && end) {
          visual.source_range_ms = [Math.round(Number(start.value || 0) * 1000), Math.round(Number(end.value || 0) * 1000)];
          const options = visual.visual_options || [visual];
          const selected = options[item.selected_visual_indices[index] || 0] || visual;
          const verified = selected.source_range_ms || [];
          item.human_visual_overrides.push(
            verified.length !== 2
            || visual.source_range_ms[0] < Number(verified[0]) - roundingToleranceMs
            || visual.source_range_ms[1] > Number(verified[1]) + roundingToleranceMs
            || visual.source_range_ms[1] - visual.source_range_ms[0] < Number(verified[1]) - Number(verified[0]) - roundingToleranceMs
          );
        }
      });
    }
  });
}
function playNextPlanReviewUnit() {
  const video = $('#plan-review-video');
  const preview = state.planReview?.preview;
  if (!video || !preview || preview.index >= preview.items.length) {
    if (video) video.pause();
    if (state.planReview) state.planReview.preview = null;
    return;
  }
  const item = preview.items[preview.index];
  video.currentTime = Number(item.src_start_ms) / 1000;
  video.play().catch(() => {});
}
function previewWholePlan() {
  syncPlanReviewInputs();
  const items = state.planReview.items.filter((item) => item.enabled !== false);
  if (!items.length) throw new Error('请至少保留一个语音单元');
  state.planReview.preview = {items, index:0};
  playNextPlanReviewUnit();
}
async function submitPlanReview() {
  syncPlanReviewInputs();
  const seconds = planReviewDuration() / 1000;
  if (seconds < 8) {
    throw new Error(`当前有效音频只有 ${seconds.toFixed(2)} 秒，正式成片必须不少于 8 秒`);
  }
  if (seconds > 60) {
    throw new Error(`当前有效音频为 ${seconds.toFixed(2)} 秒，正式成片不能超过 60 秒`);
  }
  const payload = {
    accept_short: false,
    items: state.planReview.items.map((item) => ({
      item_id:item.item_id, enabled:item.enabled !== false,
      src_start_ms:item.src_start_ms, src_end_ms:item.src_end_ms,
      selected_visual_index:item.selected_visual_index || 0,
      selected_visual_indices:item.selected_visual_indices || [],
      selected_visual_ranges:(planReviewVisualSequence(item) || []).map((visual) => visual.source_range_ms || []),
      human_visual_overrides:item.human_visual_overrides || [],
      subtitle_text:item.subtitle_text || item.text || '',
    })),
  };
  await api(`/api/jobs/${encodeURIComponent(state.planReview.jobId)}/review-plan/approve`, {method:'POST', body:JSON.stringify(payload)});
  closePlanReview();
  await refresh();
  toast('整条方案已锁定，流水线将按确认结果继续');
}
async function rejectPlanReview(mode = 'preserve_and_supplement') {
  if (!state.planReview?.jobId) return;
  syncPlanReviewInputs();
  const preserve = mode === 'preserve_and_supplement' || mode === 'preserve_and_concat_useful';
  const concatUseful = mode === 'preserve_and_concat_useful';
  const message = preserve
    ? '保留当前勾选的语音和画面，并让系统补选其他片段后重新组成方案？'
    : '放弃当前整条方案，全部重新选段？';
  if (!window.confirm(message)) return;
  const preserved_items = preserve
    ? state.planReview.items.filter((item) => item.enabled !== false).map((item) => ({
        item_id:item.item_id, order:item.order, category:item.category, text:item.text,
        subtitle_text:item.subtitle_text, src_start_ms:item.src_start_ms, src_end_ms:item.src_end_ms,
        original_src_start_ms:item.original_src_start_ms, original_src_end_ms:item.original_src_end_ms,
        segment:item.segment, visual_sequence:item.visual_sequence || [], visual_options:item.visual_options || [],
        selected_visual_index:item.selected_visual_index || 0, selected_visual_indices:item.selected_visual_indices || [],
        human_visual_overrides:item.human_visual_overrides || [],
      }))
    : [];
  await api(`/api/jobs/${encodeURIComponent(state.planReview.jobId)}/review-plan/reject`, {method:'POST', body:JSON.stringify({
    mode, preserved_items,
    reason: preserve ? '人工确认当前片段，要求保留并补选其他合适片段' : '人工审核要求放弃当前整条方案并全部重新选段',
  })});
  closePlanReview();
  await refresh();
  toast(preserve ? '已保留当前片段，正在补选其他片段' : '已退回，正在全部重新选段');
  return;
  if (!window.confirm('将当前审核方案退回步骤 4/6 重新选段，原审核方案会归档。确定继续吗？')) return;
  await api(`/api/jobs/${encodeURIComponent(state.planReview.jobId)}/review-plan/reject`, {method:'POST', body:JSON.stringify({reason:'人工审核认为当前音频或商品画面需要重新选择'})});
  closePlanReview();
  await refresh();
  toast('已退回重新选段，任务等待队列继续');
}
async function actionJob(action, id) { if (action === 'report') { state.selectedReport = id; const [reportData,candidateData] = await Promise.all([api(`/api/jobs/${id}/report`),api(`/api/jobs/${id}/candidates`)]); renderReport(reportData.report, state.jobs.find((item) => item.id === id), candidateData.candidates); setTab('reports'); return; } if (action === 'checkpoints') { const data=await api(`/api/jobs/${id}/checkpoints`); const latest=data.checkpoints[0]; toast(latest?`检查点：${latest.name}`:'尚无检查点'); return; } if (action === 'log') { $('#log-job-select').value = id; state.selectedLog = id; setTab('logs'); await loadLog(); return; } const data = await api(`/api/jobs/${id}/${action}`, {method:'POST',body:'{}'}); if (action === 'retry') state.bootstrap.jobs.unshift(data.job); await refresh(); toast(action === 'cancel' ? '已请求停止任务' : action === 'recover' ? '已排队，仅恢复剪映编辑器' : action === 'retry-checkpoint' ? '已从检查点排队，只继续未完成步骤' : action === 'resume' ? '已继续原任务' : '已重新排队'); }
async function loadLog() { const id = $('#log-job-select')?.value || state.selectedLog; if (!id) { $('#log-content').textContent = '暂无日志'; return; } state.selectedLog = id; const data = await api(`/api/jobs/${id}/log`); $('#log-content').textContent = data.log || '暂无日志'; }
function renderReport(report, job, candidates=[]) { const target = $('#report-content'); if (!report && !candidates.length) { const detail = job?.error ? `<p>${esc(job.error)}</p>` : '<p>只有完成智能分析后才会生成候选和质量门禁报告。</p>'; target.innerHTML = `<div class="empty-state visible compact-empty"><div class="empty-icon"><i data-lucide="file-question"></i></div><h3>${job?.status === 'failed' ? '该任务在生成分析结果前已失败' : '该任务还没有分析结果'}</h3>${detail}</div>`; $('#gate-summary').innerHTML = `<span class="status-dot"></span>${job ? esc(statusLabel[job.status] || job.status) : '等待任务'}`; window.lucide?.createIcons(); return; } $('#gate-summary').innerHTML = `<span class="status-dot ${report?.passed ? 'ok' : ''}"></span>${report ? (report.passed ? '全部门禁通过' : '存在未通过门禁') : '候选分析已完成'}`; const gates=report?`<div class="report-grid">${report.gates.map((gate) => `<div class="report-gate ${gate.passed ? '' : 'failed'}"><i data-lucide="${gate.passed ? 'check-circle-2' : 'circle-x'}" class="gate-check"></i><div><strong>${esc(gate.gate)}</strong><small>${esc(gate.message)}</small></div></div>`).join('')}</div>`:''; const ranked=candidates.length?`<div class="candidate-heading"><div><strong>候选片段</strong><span>${candidates.length} 条已评分</span></div></div><div class="candidate-list">${candidates.slice(0,10).map(item=>`<div class="candidate-row"><b>#${esc(item.rank||'—')}</b><div><strong>${esc((item.categories||[]).join(' · ')||'候选片段')}</strong><p>${esc(item.text||'')}</p><small>${esc(item.selection_reason||'等待评分说明')}${item.risk_flags?.length?` · 风险：${esc(item.risk_flags.join('、'))}`:''}</small></div><div class="candidate-scores"><span>总分 <b>${Math.round(Number(item.content_score||0)*100)}</b></span><span>钩子 ${Math.round(Number(item.hook_score||0)*100)}</span><span>画面 ${Math.round(Number(item.visual_score||0)*100)}</span><span>字幕 ${item.subtitle_confidence==null?'—':Math.round(Number(item.subtitle_confidence)*100)}</span></div></div>`).join('')}</div>`:''; target.innerHTML = `<div class="report-meta"><strong>${esc(job?.video_path.split(/[\\/]/).pop() || '任务分析报告')}</strong><span>${report ? (report.passed ? '可进入正式目录' : '已留在失败目录') : '等待导出门禁'}</span></div>${gates}${ranked}${report?.recut_attempts?.length ? `<div class="recut-note"><i data-lucide="rotate-ccw"></i>已自动重剪 ${report.recut_attempts.length} 轮</div>` : ''}`; window.lucide?.createIcons(); }
async function renderLatestReport() { const selected = state.jobs.find((item) => item.id === state.selectedReport); const job = selected || state.jobs[0]; if (!job) return renderReport(null); state.selectedReport = job.id; const [reportData,candidateData]=await Promise.all([api(`/api/jobs/${job.id}/report`),api(`/api/jobs/${job.id}/candidates`)]); renderReport(reportData.report, job, candidateData.candidates); }

document.addEventListener('click', async (event) => {
  const chooseVideos=event.target.closest('#agent-choose-video-btn');
  const chooseFolder=event.target.closest('#agent-choose-folder-btn');
  const newSession=event.target.closest('#agent-new-btn');
  const removeVideo=event.target.closest('[data-remove-agent-video]');
  const clearVideos=event.target.closest('#agent-clear-videos-btn');
  const multiEntry=state.pathPicker?.multi&&event.target.closest('.path-entry.video');
  const multiConfirm=state.pathPicker?.multi&&event.target.closest('#select-current-folder-btn');
  if(!chooseVideos&&!chooseFolder&&!newSession&&!removeVideo&&!clearVideos&&!multiEntry&&!multiConfirm)return;
  event.preventDefault(); event.stopImmediatePropagation();
  try {
    if (removeVideo) {
      removeAgentVideo(removeVideo.dataset.removeAgentVideo);
      return;
    }
    if (clearVideos) {
      state.agentVideos = [];
      renderAgentSources();
      return;
    }
    if(chooseVideos)return await openPathPicker('video','agent','',true);
    if(chooseFolder)return await openPathPicker('folder','agent','');
    if(newSession){state.agentVideos=[];renderAgentSources();$('#agent-prompt').value='';return;}
    if(multiEntry){const key=multiEntry.dataset.path.toLocaleLowerCase();if(state.pathPicker.selected.has(key))state.pathPicker.selected.delete(key);else state.pathPicker.selected.set(key,multiEntry.dataset.path);return await loadPath(state.pathPicker.current);}
    if(!state.pathPicker.selected.size)throw new Error('请至少勾选一个视频');
    applyPickedPaths([...state.pathPicker.selected.values()]);
  } catch(error) { toast(error.message); }
}, true);

document.addEventListener('click', async (event) => { const nav = event.target.closest('[data-tab]'); if (nav) return setTab(nav.dataset.tab); const jump = event.target.closest('[data-tab-jump]'); if (jump) return setTab(jump.dataset.tabJump); const skillCard=event.target.closest('[data-skill-path]'); if(skillCard) return showSkill(skillCard.dataset.skillPath); const useSkill=event.target.closest('[data-use-skill]'); if(useSkill){ setTab('agent'); $('#agent-skill').value=useSkill.dataset.useSkill; $('#agent-prompt').value=(state.bootstrap.skills.find(s=>s.path===useSkill.dataset.useSkill)?.command||'')+' '; $('#agent-prompt').focus(); return; } const suggestion=event.target.closest('[data-agent-prompt]'); if(suggestion){ $('#agent-prompt').value=suggestion.dataset.agentPrompt; $('#agent-prompt').focus(); return; } const action = event.target.closest('[data-action]'); if (action) { try { await actionJob(action.dataset.action, action.dataset.id); } catch (error) { toast(error.message); } return; } if(event.target.closest('#agent-choose-video-btn')){ try{ await openPathPicker('video','agent',''); }catch(error){toast(error.message);} } if(event.target.closest('#agent-submit-btn')){ try{await submitAgent();}catch(error){toast(error.message);} } if(event.target.closest('#agent-new-btn')){ state.agentVideo=''; $('#agent-video-name').textContent='尚未选择视频'; $('#agent-video-path').textContent='先选择一条本地素材'; $('#agent-prompt').value=''; } if (event.target.closest('#add-video-btn,#empty-add-btn')) openJobModal(); if (event.target.closest('#modal-choose-video-btn')) { try { await chooseVideo(); } catch (error) { toast(error.message); } } if (event.target.closest('#modal-choose-folder-btn')) { try { await chooseFolder(); } catch (error) { toast(error.message); } } const pathEntry = event.target.closest('.path-entry'); if (pathEntry) { try { if (pathEntry.dataset.kind === 'folder') await loadPath(pathEntry.dataset.path); else applyPickedPath(pathEntry.dataset.path); } catch (error) { toast(error.message); } } if (event.target.closest('#path-roots-btn')) { try { await loadPath(''); } catch (error) { toast(error.message); } } if (event.target.closest('#path-parent-btn')) { try { await loadPath(state.pathPicker?.parent || ''); } catch (error) { toast(error.message); } } if (event.target.closest('#select-current-folder-btn') && state.pathPicker?.current) applyPickedPath(state.pathPicker.current); if (event.target.closest('#close-path-modal-btn') || event.target.id === 'path-modal') closePathPicker(); if (event.target.closest('#submit-job-btn')) { try { await createJob(); } catch (error) { toast(error.message); } } if (event.target.closest('#close-modal-btn,#cancel-modal-btn') || event.target.id === 'job-modal') closeJobModal(); if (event.target.closest('#refresh-btn')) { try { await refresh(); toast('数据已刷新'); } catch (error) { toast(error.message); } } if (event.target.closest('#open-output-btn')) { try { await api('/api/open-path',{method:'POST',body:JSON.stringify({path:state.bootstrap.paths.official})}); } catch (error) { toast(error.message); } } if (event.target.closest('#choose-watch-btn')) { try { await chooseWatch(); } catch (error) { toast(error.message); } } if (event.target.closest('#save-watch-btn')) { try { await saveSettings(true); } catch (error) { toast(error.message); } } if (event.target.closest('#save-settings-btn')) { try { await saveSettings(false); } catch (error) { toast(error.message); } } if (event.target.closest('#save-review-policy-btn')) { try { await saveReviewPolicy(); } catch (error) { toast(error.message); } } if (event.target.closest('#rollback-review-policy-btn')) { try { await rollbackReviewPolicy(); } catch (error) { toast(error.message); } } if (event.target.closest('#recheck-btn')) { try { const data = await api('/api/environment'); state.bootstrap.environment = data; renderEnvironment(data); toast('预检已更新'); } catch (error) { toast(error.message); } } if (event.target.closest('#refresh-log-btn')) { try { await loadLog(); } catch (error) { toast(error.message); } } });
$('#default-model-profile')?.addEventListener('change', renderModelRoles);
$('#agent-model-profile')?.addEventListener('change', () => { const p=state.bootstrap.model_profiles.find(x=>x.path===$('#agent-model-profile').value); if(p) $('#runtime-model').textContent=`${p.supervisor.provider} / ${p.supervisor.model}`; });
$('#agent-style')?.addEventListener('change', renderAgentStylePreview);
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
    if(event.target.closest('#profile-save-btn')) return await saveCustomProfile(false);
    if(event.target.closest('#profile-save-default-btn')) return await saveCustomProfile(true);
    if(event.target.closest('#profile-default-btn')) return await setDefaultAutomationProfile();
    if(event.target.closest('#profile-delete-btn')) return await deleteAutomationProfile();
    if(event.target.closest('#save-global-agent-btn')) return await saveGlobalAgent();
    const runtimeChoice=event.target.closest('.runtime-choice'); if(runtimeChoice){ $$('.runtime-choice').forEach(item=>item.classList.remove('active')); runtimeChoice.classList.add('active'); }
  } catch (error) { toast(error.message); }
});

document.addEventListener('change', (event) => {
  const select = event.target.closest('[data-plan-sequence-visual]');
  if (!select || !state.planReview) return;
  const row = select.closest('[data-plan-item]');
  const item = state.planReview.items.find((candidate) => candidate.item_id === row?.dataset.planItem);
  if (!item) return;
  const sequence = planReviewVisualSequence(item);
  const slotIndex = Number(select.dataset.planSequenceVisual || 0);
  const visual = sequence[slotIndex];
  const options = visual?.visual_options || [visual];
  const selected = options[Number(select.value || 0)];
  const range = selected?.source_range_ms || [];
  const starts = row.querySelectorAll('[data-plan-sequence-start]');
  const ends = row.querySelectorAll('[data-plan-sequence-end]');
  if (range.length === 2 && starts[slotIndex] && ends[slotIndex]) {
    starts[slotIndex].value = (Number(range[0]) / 1000).toFixed(3);
    ends[slotIndex].value = (Number(range[1]) / 1000).toFixed(3);
  }
});
const reviewStatusLabel = {approved:'自动审核通过', needs_review:'自动审核待确认', rejected:'自动审核拒绝'};
const userReviewLabel = {satisfied:'已标记满意', needs_recut:'已标记需要修复', rejected:'已标记不满意'};

document.addEventListener('change', (event) => {
  const startInput = event.target.closest('[data-plan-sequence-start]');
  if (!startInput || !state.planReview) return;
  const row = startInput.closest('[data-plan-item]');
  const item = state.planReview.items.find((candidate) => candidate.item_id === row?.dataset.planItem);
  if (!item) return;
  const starts = [...row.querySelectorAll('[data-plan-sequence-start]')];
  const ends = [...row.querySelectorAll('[data-plan-sequence-end]')];
  const slotIndex = starts.indexOf(startInput);
  const visual = planReviewVisualSequence(item)[slotIndex];
  const selectedIndex = Number(row.querySelectorAll('[data-plan-sequence-visual]')[slotIndex]?.value || 0);
  const selected = (visual?.visual_options || [visual])[selectedIndex] || visual;
  const verifiedRange = selected?.source_range_ms || visual?.source_range_ms || [];
  if (verifiedRange.length !== 2 || !ends[slotIndex]) return;
  const requiredSeconds = (Number(verifiedRange[1]) - Number(verifiedRange[0])) / 1000;
  const requestedStart = Number(startInput.value || 0);
  ends[slotIndex].value = (requestedStart + requiredSeconds).toFixed(3);
  const video = $('#plan-review-video');
  if (video) video.currentTime = Math.max(0, requestedStart);
});

function candidateReviewMarkup(item) {
  const auto = item.auto_review || {};
  const user = item.user_review;
  const autoClass = auto.status || 'needs_review';
  const userClass = user?.status || '';
  const autoText = `${reviewStatusLabel[autoClass] || '自动审核待确认'}${auto.reasons?.length ? ` · ${esc(auto.reasons.join('、'))}` : ''}`;
  return `<div class="candidate-review-meta"><span class="auto-review-pill ${esc(autoClass)}">${esc(autoText)}</span>${user ? `<span class="user-review-pill ${esc(userClass)}">${esc(userReviewLabel[userClass] || userClass)}</span>` : ''}<button class="secondary-button compact review-open-button" data-review-candidate="${esc(item.candidate_id)}"><i data-lucide="eye"></i>${user ? '重新审核' : '打开审核'}</button></div>`;
}

const reviewSeconds = (value) => `${(Number(value || 0) / 1000).toFixed(2)}s`;
const reviewSentenceStart = (item) => Number(item.start_ms ?? item.start ?? 0);
const reviewSentenceEnd = (item) => Number(item.end_ms ?? item.end ?? reviewSentenceStart(item));

function renderReviewSubtitles(query = '') {
  const target = $('#review-subtitle-list');
  const candidate = state.activeReviewCandidate;
  if (!target || !candidate) return;
  const sentences = Array.isArray(candidate.sentences) ? candidate.sentences : [];
  const needle = String(query || '').trim().toLowerCase();
  const filtered = sentences.filter((item) => !needle || String(item.text || '').toLowerCase().includes(needle));
  if (!filtered.length) {
    target.innerHTML = `<div class="review-subtitle-empty">${sentences.length ? '没有匹配的字幕，请换一个关键词' : '当前候选没有逐句字幕数据'}</div>`;
    return;
  }
  target.innerHTML = filtered.map((item, index) => {
    const start = reviewSentenceStart(item);
    const end = reviewSentenceEnd(item);
    return `<div class="review-subtitle-row" data-review-subtitle-row="${start}"><span class="review-subtitle-time">${reviewSeconds(start)}–${reviewSeconds(end)}</span><button class="review-subtitle-cue" data-review-cue-start="${start}" data-review-cue-end="${end}">${esc(item.text || '（无文字）')}</button><div class="review-subtitle-edge"><button type="button" data-review-subtitle-edge="start" data-start-ms="${start}" data-end-ms="${end}">设为开始</button><button type="button" data-review-subtitle-edge="end" data-start-ms="${start}" data-end-ms="${end}">设为结束</button></div></div>`;
  }).join('');
}

function syncReviewSubtitleOverlay() {
  const video = $('#review-video');
  const overlay = $('#review-subtitle-overlay');
  const candidate = state.activeReviewCandidate;
  if (!video || !overlay || !candidate) return;
  const timestamp = Number(video.currentTime || 0) * 1000;
  const sentences = Array.isArray(candidate.sentences) ? candidate.sentences : [];
  const active = sentences.find((item) => {
    const start = reviewSentenceStart(item);
    const end = reviewSentenceEnd(item);
    return timestamp >= start && timestamp < end;
  });
  const candidateStart = Number(candidate.start_ms || 0);
  const candidateEnd = Number(candidate.end_ms || candidateStart);
  const nextText = active
    ? String(active.text || '').trim()
    : (!sentences.length && timestamp >= candidateStart && timestamp < candidateEnd
      ? String(candidate.text || '').trim()
      : '');
  if (overlay.textContent !== nextText) overlay.textContent = nextText;
  $$('.review-subtitle-row').forEach((row) => {
    const start = Number(row.dataset.reviewSubtitleRow || 0);
    const end = Number(row.querySelector('[data-review-cue-end]')?.dataset.reviewCueEnd || start);
    row.classList.toggle('active', Boolean(active) && timestamp >= start && timestamp < end);
  });
}

function setReviewEdge(edge, valueMs, seek = true) {
  const value = Math.max(0, Number(valueMs || 0));
  const input = edge === 'end' ? $('#review-end-seconds') : $('#review-start-seconds');
  if (input) input.value = (value / 1000).toFixed(2);
  if (seek) {
    const video = $('#review-video');
    if (video && Number.isFinite(value)) { video.currentTime = value / 1000; syncReviewSubtitleOverlay(); }
  }
}

function openReviewModal(candidateId) {
  const candidate = state.reviewCandidates?.get(candidateId);
  if (!candidate || !state.selectedReport) return;
  state.activeReviewCandidate = candidate;
  const modal = $('#review-modal');
  const start = Number(candidate.start_ms || 0) / 1000;
  const end = Number(candidate.end_ms || 0) / 1000;
  $('#review-modal-title').textContent = `候选片段审核 · ${candidate.variant || candidate.candidate_id}`;
  $('#review-start-seconds').value = start.toFixed(2);
  $('#review-end-seconds').value = end.toFixed(2);
  $('#review-start-text').value = candidate.user_review?.correct_start_text || '';
  $('#review-end-text').value = candidate.user_review?.correct_end_text || '';
  $('#review-subtitle-correction').value = candidate.user_review?.subtitle_corrections?.[0]?.corrected || '';
  $('#review-comment').value = candidate.user_review?.comment || '';
  $('#review-subtitle-search').value = '';
  $('#review-apply-instruction').checked = false;
  if ($('#submit-review-btn')) $('#submit-review-btn').lastChild.textContent = '保存审核反馈';
  $$('#review-modal input[type="checkbox"]').forEach((item) => { item.checked = !!candidate.user_review?.reason_codes?.includes(item.value); });
  $$('.review-choice').forEach((item) => item.classList.toggle('selected', item.dataset.reviewStatus === candidate.user_review?.status));
  const auto = candidate.auto_review || {};
  $('#review-auto-status').textContent = `${reviewStatusLabel[auto.status] || '自动审核待确认'}：${auto.reasons?.length ? auto.reasons.join('、') : '未发现硬性问题，请进行人工确认'}`;
  $('#review-transcript').textContent = candidate.text || '候选字幕暂不可用';
  renderReviewSubtitles();
  const video = $('#review-video');
  video.src = `${candidate.media_url || `/api/jobs/${encodeURIComponent(state.selectedReport)}/source`}?t=${Date.now()}`;
  video.onloadedmetadata = () => { video.currentTime = start; syncReviewSubtitleOverlay(); };
  video.ontimeupdate = () => { syncReviewSubtitleOverlay(); if (Number(video.currentTime) >= end && end > start) video.pause(); };
  modal.classList.add('open'); modal.setAttribute('aria-hidden', 'false');
  window.lucide?.createIcons();
}

function closeReviewModal() {
  const video = $('#review-video');
  if (video) { video.pause(); video.removeAttribute('src'); video.load(); }
  const overlay = $('#review-subtitle-overlay');
  if (overlay) overlay.textContent = '';
  const modal = $('#review-modal');
  if (modal) { modal.classList.remove('open'); modal.setAttribute('aria-hidden', 'true'); }
  state.activeReviewCandidate = null;
}

function startReviewGesture(event) {
  if (event.pointerType === 'mouse' && event.button !== 0) return;
  state.reviewGesture = { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, horizontal: false };
}

function moveReviewGesture(event) {
  const gesture = state.reviewGesture;
  if (!gesture || gesture.pointerId !== event.pointerId) return;
  const dx = event.clientX - gesture.startX;
  const dy = event.clientY - gesture.startY;
  if (Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(dy)) {
    gesture.horizontal = true;
    event.preventDefault();
    event.stopPropagation();
  }
}

function endReviewGesture(event) {
  const gesture = state.reviewGesture;
  if (!gesture || gesture.pointerId !== event.pointerId) return;
  window.setTimeout(() => { if (state.reviewGesture === gesture) state.reviewGesture = null; }, 400);
}

function parseReviewRangeFromComment() {
  const text = $('#review-comment')?.value || '';
  const unit = '(?:\\u79d2|s)';
  // Prefer "5秒开始 / 24秒结束" so the later end phrase is not mistaken
  // for the start when both appear in one sentence.
  const startMatch = text.match(new RegExp('(\\d+(?:\\.\\d+)?)\\s*' + unit + '\\s*(?:\\u5f00\\u5934|\\u5f00\\u59cb)', 'i'))
    || text.match(new RegExp(`(?:\\u5f00\\u5934|\\u5f00\\u59cb)\\s*(?:\\u4ece|\\u5728|\\u4e3a|\\u5230)?\\s*(\\d+(?:\\.\\d+)?)\\s*${unit}`, 'i'));
  const endMatch = text.match(new RegExp('(\\d+(?:\\.\\d+)?)\\s*' + unit + '\\s*(?:\\u7ed3\\u5c3e|\\u7ed3\\u675f)', 'i'))
    || text.match(new RegExp(`(?:\\u7ed3\\u5c3e|\\u7ed3\\u675f)(?:\\u8fb9\\u754c)?\\s*(?:\\u5ef6\\u8fdf|\\u63a8\\u8fdf)?\\s*(?:\\u4ece|\\u5728|\\u5230|\\u4e3a)?\\s*(\\d+(?:\\.\\d+)?)\\s*${unit}`, 'i'));
  return {
    start: startMatch ? Number(startMatch[1]) : null,
    end: endMatch ? Number(endMatch[1]) : null,
  };
}

function syncReviewRangeFromComment() {
  const parsed = parseReviewRangeFromComment();
  const startInput = $('#review-start-seconds');
  const endInput = $('#review-end-seconds');
  // Numeric fields are authoritative. Natural-language times only fill an
  // empty field, so an explicit manual value is never overwritten.
  if (startInput && !startInput.value.trim() && parsed.start != null) startInput.value = parsed.start.toFixed(2);
  if (endInput && !endInput.value.trim() && parsed.end != null) endInput.value = parsed.end.toFixed(2);
}

async function submitReview() {
  const candidate = state.activeReviewCandidate;
  const selected = $('.review-choice.selected');
  if (!candidate || !selected) throw new Error('请先选择满意、不满意或需要修复');
  syncReviewRangeFromComment();
  const start = Number($('#review-start-seconds').value) * 1000;
  const end = Number($('#review-end-seconds').value) * 1000;
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) throw new Error('审核边界无效');
  let applyInstruction = $('#review-apply-instruction')?.checked;
  let comment = $('#review-comment').value.trim();
  const subtitleCorrection = $('#review-subtitle-correction')?.value.trim() || '';
  // Subtitle-only corrections are valid regeneration instructions.
  if (applyInstruction && !comment && subtitleCorrection) comment = '按人工字幕修正重新生成';
  // Natural-language instructions are optional; the checkbox triggers regeneration
  // using the boundary and review fields when the text area is empty.
  const shouldRegenerate = Boolean(applyInstruction);
  applyInstruction = shouldRegenerate;
  if (applyInstruction && !comment) throw new Error('请先填写自然语言修改要求或字幕修正');
  if (applyInstruction && selected.dataset.reviewStatus !== 'needs_recut') throw new Error('请先选择“需要修复”，再按说明重新生成');
  const reasonCodes = $$('#review-modal input[type="checkbox"]:checked').map((item) => item.value);
  const result = await api(`/api/jobs/${encodeURIComponent(state.selectedReport)}/reviews`, {
    method: 'POST',
    body: JSON.stringify({
      candidate_id: candidate.candidate_id,
      status: selected.dataset.reviewStatus,
      reason_codes: reasonCodes,
      correct_start_ms: Math.round(start),
      correct_end_ms: Math.round(end),
      correct_start_text: $('#review-start-text').value.trim(),
      correct_end_text: $('#review-end-text').value.trim(),
      subtitle_correction_text: $('#review-subtitle-correction').value.trim(),
      comment,
      apply_instruction: applyInstruction,
    }),
  });
  closeReviewModal();
  const [reportData, candidateData] = await Promise.all([
    api(`/api/jobs/${encodeURIComponent(state.selectedReport)}/report`),
    api(`/api/jobs/${encodeURIComponent(state.selectedReport)}/candidates`),
  ]);
  renderReport(reportData.report, state.jobs.find((item) => item.id === state.selectedReport), candidateData.candidates);
  toast(result.regeneration?.job_id ? '审核反馈已保存，已按自然语言要求创建重新生成任务' : result.regeneration?.error ? `反馈已保存，但重新生成未排队：${result.regeneration.error}` : '审核反馈已保存，已进入长期记忆');
}

function renderReport(report, job, candidates = []) {
  const target = $('#report-content');
  state.currentReport = report;
  state.reviewCandidates = new Map(candidates.map((item) => [item.candidate_id, item]));
  if (!report && !candidates.length) {
    const detail = job?.error ? `<p>${esc(job.error)}</p>` : '<p>只有完成智能分析后才会生成候选和质量门禁报告。</p>';
    target.innerHTML = `<div class="empty-state visible compact-empty"><div class="empty-icon"><i data-lucide="file-question"></i></div><h3>${job?.status === 'failed' ? '该任务在生成分析结果前已失败' : '该任务还没有分析结果'}</h3>${detail}</div>`;
    $('#gate-summary').innerHTML = `<span class="status-dot"></span>${job ? esc(statusLabel[job.status] || job.status) : '等待任务'}`;
    window.lucide?.createIcons(); return;
  }
  $('#gate-summary').innerHTML = `<span class="status-dot ${report?.passed ? 'ok' : ''}"></span>${report ? (report.passed ? '全部门禁通过' : '存在未通过门禁') : '候选分析已完成'}`;
  const gates = report ? `<div class="report-grid">${report.gates.map((gate) => `<div class="report-gate ${gate.passed ? '' : 'failed'}"><i data-lucide="${gate.passed ? 'check-circle-2' : 'circle-x'}" class="gate-check"></i><div><strong>${esc(gate.gate)}</strong><small>${esc(gate.message)}</small></div></div>`).join('')}</div>` : '';
  const reviewNotice = !candidates.length ? '<div class="review-data-warning"><strong>当前没有候选审核数据</strong><span>质量门禁通过不等于人工审核完成；请重新运行智能分析生成候选片段后再审核。</span></div>' : '';
  const ranked = candidates.length ? `<div class="candidate-heading"><div><strong>候选片段与人工审核</strong><span>${candidates.length} 条已自动审核</span></div></div><div class="candidate-list">${candidates.slice(0, 20).map((item) => `<div class="candidate-row ${item.user_review ? `review-${esc(item.user_review.status)}` : ''}"><b>#${esc(item.rank || '—')}</b><div><strong>${esc((item.categories || []).join(' · ') || '候选片段')}</strong><p>${esc(item.text || '')}</p><small>${esc(item.selection_reason || '等待评分说明')}${item.risk_flags?.length ? ` · 风险：${esc(item.risk_flags.join('、'))}` : ''}</small>${candidateReviewMarkup(item)}</div><div class="candidate-scores"><span>总分 <b>${Math.round(Number(item.content_score || 0) * 100)}</b></span><span>钩子 ${Math.round(Number(item.hook_score || 0) * 100)}</span><span>画面 ${Math.round(Number(item.visual_score || 0) * 100)}</span><span>字幕 ${item.subtitle_confidence == null ? '—' : Math.round(Number(item.subtitle_confidence) * 100)}</span></div></div>`).join('')}</div>` : '';
  target.innerHTML = `<div class="report-meta"><strong>${esc(job?.video_path?.split(/[\\/]/).pop() || '任务分析报告')}</strong><span>${report ? (report.passed ? '可进入正式目录' : '已留在失败目录') : '等待导出门禁'}</span></div>${gates}${reviewNotice}${ranked}${report?.recut_attempts?.length ? `<div class="recut-note"><i data-lucide="rotate-ccw"></i>已自动重剪 ${report.recut_attempts.length} 轮</div>` : ''}`;
  window.lucide?.createIcons();
}

document.addEventListener('click', async (event) => {
  const open = event.target.closest('[data-review-candidate]');
  if (open) return openReviewModal(open.dataset.reviewCandidate);
  if (event.target.closest('#close-review-modal-btn,#cancel-review-btn')) return closeReviewModal();
  if (event.target.id === 'review-modal') {
    if (state.reviewGesture?.horizontal) { state.reviewGesture = null; return; }
    return closeReviewModal();
  }
  const choice = event.target.closest('[data-review-status]');
  if (choice) { $$('.review-choice').forEach((item) => item.classList.remove('selected')); choice.classList.add('selected'); return; }
  const cue = event.target.closest('[data-review-cue-start]');
  if (cue) {
    const video = $('#review-video');
    if (video) { video.currentTime = Number(cue.dataset.reviewCueStart) / 1000; syncReviewSubtitleOverlay(); }
    $$('.review-subtitle-row').forEach((item) => item.classList.remove('active'));
    cue.closest('.review-subtitle-row')?.classList.add('active');
    return;
  }
  const subtitleEdge = event.target.closest('[data-review-subtitle-edge]');
  if (subtitleEdge) {
    setReviewEdge(subtitleEdge.dataset.reviewSubtitleEdge, subtitleEdge.dataset[subtitleEdge.dataset.reviewSubtitleEdge === 'end' ? 'endMs' : 'startMs']);
    return;
  }
  const edge = event.target.closest('[data-review-edge]');
  if (edge) { setReviewEdge(edge.dataset.reviewEdge, ($('#review-video')?.currentTime || 0) * 1000); return; }
  if (event.target.closest('[data-review-seek-current]')) {
    const video = $('#review-video');
    if (video) { video.currentTime = Number($('#review-start-seconds')?.value || 0); syncReviewSubtitleOverlay(); }
    return;
  }
  if (event.target.closest('#submit-review-btn')) { try { await submitReview(); } catch (error) { toast(error.message); } }
});
$('#review-comment')?.addEventListener('blur', syncReviewRangeFromComment);
$('#review-subtitle-search')?.addEventListener('input', (event) => renderReviewSubtitles(event.target.value));
$('#review-modal')?.addEventListener('pointerdown', startReviewGesture, { passive: true });
$('#review-modal')?.addEventListener('pointermove', moveReviewGesture, { passive: false });
$('#review-modal')?.addEventListener('pointerup', endReviewGesture, { passive: true });
$('#review-modal')?.addEventListener('pointercancel', endReviewGesture, { passive: true });
$('#review-apply-instruction')?.addEventListener('change', (event) => {
  const button = $('#submit-review-btn');
  if (button) button.lastChild.textContent = event.target.checked ? '保存并重新生成' : '保存审核反馈';
});

function pairedReviewMarkup(item) {
  const data = item.data || {};
  const alignment = Array.isArray(data.alignment) ? data.alignment : [];
  const decisions = data.review_decisions || {};
  const uncertain = alignment.map((row, index) => ({row, index})).filter(({row}) => (
    row && row.original_index != null && Number(row.confidence || 0) < 0.75
  ));
  if (!data.alignment_summary?.review_required || !uncertain.length || item.status !== 'completed') return '';
  const rows = uncertain.map(({row, index}) => {
    const selected = decisions[String(index)] || row.review_decision || '';
    const sourceOnly = row.status === 'source_only';
    const label = sourceOnly
      ? `原话：${row.original_text || '—'} · 未在成片中自动对齐，请判断是否为删掉的内容`
      : `原话：${row.original_text || '—'}${row.finished_text ? ` · 成片：${row.finished_text}` : ''}`;
    const confidence = sourceOnly ? '待判断' : `置信度 ${(Number(row.confidence || 0) * 100).toFixed(1)}%`;
    return `<div class="pair-review-item"><div><small>${esc(label)}</small><b>${esc(confidence)}</b></div><div class="pair-review-actions"><button class="text-button compact ${selected === 'keep' ? 'selected' : ''}" data-pair-decision="keep" data-reference-id="${esc(item.reference_id)}" data-alignment-index="${index}">保留</button><button class="text-button compact ${selected === 'delete' ? 'selected danger' : ''}" data-pair-decision="delete" data-reference-id="${esc(item.reference_id)}" data-alignment-index="${index}">删除</button><button class="text-button compact ${selected === 'ignore' ? 'selected' : ''}" data-pair-decision="ignore" data-reference-id="${esc(item.reference_id)}" data-alignment-index="${index}">忽略</button></div></div>`;
  }).join('');
  return `<div class="pair-review-box"><strong>有 ${uncertain.length} 条语句需要判断</strong>${rows}</div>`;
}

function renderReferenceSamples(payload = state.bootstrap?.reference_samples) {
  const list = $('#reference-sample-list');
  if (!list || !payload) return;
  const samples = payload.samples || [];
  const calibration = payload.calibration || {};
  const summary = $('#reference-calibration-summary');
  if (summary) summary.textContent = `${calibration.sample_count || 0} 条已完成分析 · 偏好开头 ${calibration.preferred_opening_state || '未形成'} · 偏好结尾 ${calibration.preferred_ending_state || '未形成'}`;
  list.innerHTML = samples.length ? samples.map((item) => {
    const name = String(item.source_path || '').split(/[\\/]/).pop() || item.source_path;
    const status = item.status || 'queued';
    const pair = item.data?.alignment_summary;
    const learned = `${item.data?.learning_summary?.audio_segments_learned || item.data?.audio_profile?.segment_count || 0} 个音频片段 + ${item.data?.product_candidate_count || 0} 个画面片段已纳入偏好`;
    const pairDetail = pair ? `自动配对：保留 ${pair.matched_high_confidence || 0} 条，删除 ${pair.unmatched_source_sentences || 0} 条${pair.negative_learning_deferred ? '，低置信度存在，删除偏好暂缓' : ''}` : '';
    const detail = status === 'failed' ? item.error : status === 'completed' ? (pairDetail || learned) : '正在分析音频与画面';
    return `<div class="reference-sample-entry"><div class="reference-sample-row"><span class="reference-icon ${esc(status)}"><i data-lucide="${status === 'completed' ? 'check' : status === 'failed' ? 'circle-x' : 'loader-circle'}"></i></span><div><strong title="${esc(item.source_path || '')}">${esc(name)}</strong><small>${esc(detail || '')}</small></div></div>${pairedReviewMarkup(item)}</div>`;
  }).join('') : '<div class="reference-empty">还没有对标样本</div>';
  window.lucide?.createIcons();
}

async function submitReferenceSamples() {
  const raw = $('#reference-path')?.value.trim();
  const paths = raw ? raw.split(';').map((item) => item.trim()).filter(Boolean) : state.referencePaths;
  if (!paths.length) throw new Error('请选择对标视频或文件夹');
  const skill = state.bootstrap.settings.default_skill;
  const data = await api('/api/reference-samples', {method:'POST', body:JSON.stringify({paths, skill_path:skill})});
  state.referencePaths = [];
  $('#reference-path').value = '';
  $('#reference-status').textContent = `已加入 ${data.samples.length} 条分析任务，可在本页查看进度`;
  await refresh();
  setTab('reference');
}

document.addEventListener('click', async (event) => {
  try {
    if (event.target.closest('#reference-choose-video-btn')) return await openPathPicker('video', 'reference', '', false);
    if (event.target.closest('#reference-choose-folder-btn')) return await openPathPicker('folder', 'reference', '');
    if (event.target.closest('#reference-add-btn')) return await submitReferenceSamples();
  } catch (error) { toast(error.message); }
});

document.addEventListener('click', async (event) => {
  const picker = state.pathPicker;
  if (!['reference', 'paired-original', 'paired-finished'].includes(picker?.target)) return;
  const entry = event.target.closest('.path-entry');
  const confirm = event.target.closest('#select-current-folder-btn');
  if (!entry && !confirm) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  try {
    if (entry && entry.dataset.kind === 'folder') return await loadPath(entry.dataset.path);
    if (entry && entry.dataset.kind === 'video') {
      if (picker.target === 'reference') {
        state.referencePaths = [entry.dataset.path];
        $('#reference-path').value = entry.dataset.path;
      } else {
        const input = picker.target === 'paired-original' ? $('#paired-original-path') : $('#paired-finished-path');
        if (input) input.value = entry.dataset.path;
      }
      closePathPicker();
      return;
    }
    if (confirm && picker.current) {
      if (picker.target === 'reference') {
        state.referencePaths = [picker.current];
        $('#reference-path').value = picker.current;
      } else {
        const input = picker.target === 'paired-original' ? $('#paired-original-path') : $('#paired-finished-path');
        if (input) input.value = picker.current;
      }
      closePathPicker();
    }
  } catch (error) { toast(error.message); }
}, true);

document.addEventListener('click', async (event) => {
  const open = event.target.closest('[data-action="plan-review"]');
  const close = event.target.closest('#close-plan-review-btn,#cancel-plan-review-btn');
  const approve = event.target.closest('#approve-plan-review-btn');
  const reject = event.target.closest('#reject-plan-review-btn');
  const concatUseful = event.target.closest('#concat-useful-plan-review-btn');
  const reselectAll = event.target.closest('#reselect-all-plan-review-btn');
  const preview = event.target.closest('#preview-plan-review-btn');
  const move = event.target.closest('[data-plan-move]');
  const backdrop = event.target.id === 'plan-review-modal';
  if (!open && !close && !approve && !reject && !reselectAll && !preview && !move && !backdrop) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  try {
    if (open) return await openPlanReview(open.dataset.id);
    if (close || backdrop) return closePlanReview();
    if (approve) return await submitPlanReview();
    if (reject) return await rejectPlanReview('preserve_and_supplement');
    if (concatUseful) return await rejectPlanReview('preserve_and_concat_useful');
    if (reselectAll) return await rejectPlanReview('reselect_all');
    if (preview) return previewWholePlan();
    syncPlanReviewInputs();
    const row = move.closest('[data-plan-item]');
    const index = state.planReview.items.findIndex((item) => item.item_id === row.dataset.planItem);
    const target = move.dataset.planMove === 'up' ? index - 1 : index + 1;
    if (target >= 0 && target < state.planReview.items.length) {
      [state.planReview.items[index], state.planReview.items[target]] = [state.planReview.items[target], state.planReview.items[index]];
      renderPlanReview();
    }
  } catch (error) { toast(error.message); }
}, true);
document.addEventListener('input', (event) => {
  if (!event.target.closest('#plan-review-modal')) return;
  syncPlanReviewInputs();
  const seconds = planReviewDuration() / 1000;
  $('#plan-review-duration').textContent = `当前有效音频 ${seconds.toFixed(2)} 秒 · 最低 8 秒，目标 10–16 秒，上限 60 秒`;
  $('#plan-review-short-wrap').hidden = seconds >= 8;
  updatePlanReviewApprovalState();
});
$('#plan-review-video')?.addEventListener('timeupdate', () => {
  const video = $('#plan-review-video');
  const preview = state.planReview?.preview;
  const item = preview?.items?.[preview.index];
  if (!video || !item || video.currentTime * 1000 < Number(item.src_end_ms) - 30) return;
  preview.index += 1;
  playNextPlanReviewUnit();
});

(async function init() { try { await refresh(); window.lucide?.createIcons(); setInterval(async () => { try { await refresh({hydrateForms:false}); if (state.selectedLog && $('#logs-tab')?.classList.contains('active')) await loadLog(); } catch {} }, 1000); } catch (error) { toast(error.message); } })();
