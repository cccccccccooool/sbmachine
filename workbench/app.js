'use strict';

(function () {
  const byId = (id) => document.getElementById(id);

  const PASS2_PHASE_DEFS = [
    ['phase2_yolo', 'Phase2 YOLO/OCR 对轴'],
    ['phase3a_semantic', 'Phase3a 规则事实'],
    ['phase3b_semantic', 'Phase3b 风格写稿'],
    ['phase3c_render', 'Phase3c LLM-C 选版'],
    ['phase4a_synthesize', 'Phase4a TTS 合成'],
    ['phase4b_mux', 'Phase4b 混流出片'],
  ];

  // ── P2 选段工作台状态 ──
  const video = byId('video');
  const runsSelect = byId('runs');
  const thumbnails = new Map();
  const markedCuts = new Map();
  let runName = null;
  let snapshot = null;
  let previewId = null;
  let pendingSeek = null;
  let partFilter = 'all'; // 'all' | 'outliers'
  let wbBusy = false;

  // ── 全流程会话状态 ──
  let pipelineState = null;
  let previousPhaseMode = null;
  let setupTouchedRunName = false;
  let drawerEditor = null;
  let eventSource = null;

  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }

  function btn(text, action, disabled = false, cls = '') {
    const node = el('button', text, cls);
    node.type = 'button';
    node.disabled = disabled;
    node.addEventListener('click', action);
    return node;
  }

  async function requestJson(url, payload) {
    const response = await fetch(url, payload === undefined ? undefined : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const doc = await response.json();
    if (response.status === 409 && url.startsWith('/api/runs/')) {
      snapshot = doc;
      renderWorkbench();
    }
    if (!response.ok) throw new Error(doc.error || `HTTP ${response.status}`);
    return doc;
  }

  function setGlobalNotice(text = '', isError = false) {
    const node = byId('global-status');
    if (!text) {
      node.hidden = true;
      node.textContent = '';
      return;
    }
    node.hidden = false;
    node.className = isError ? 'alert err' : 'alert info';
    node.textContent = text;
  }

  function wbMessage(text, isError = false) {
    const bar = byId('wb-status-bar');
    bar.textContent = text;
    bar.className = isError ? 'alert err' : 'alert info';
  }

  function runEndpoint(resource = '') {
    return `/api/runs/${encodeURIComponent(runName)}${resource}`;
  }

  function seconds(val) {
    return Number(Number(val).toFixed(3));
  }

  function intervalText(part) {
    return `${seconds(part.start_sec)}–${seconds(part.end_sec)} 秒（${seconds(part.end_sec - part.start_sec)} 秒）`;
  }

  function durationKind(part) {
    const dur = part.end_sec - part.start_sec;
    const minSec = snapshot?.duration_min_sec ?? 60.0;
    const maxSec = snapshot?.duration_max_sec ?? 180.0;
    if (dur < minSec) return { kind: 'short', label: '偏短', cls: 'b-err' };
    if (dur > maxSec) return { kind: 'long', label: '偏长', cls: 'b-warn' };
    return { kind: 'normal', label: '正常', cls: 'b-ok' };
  }

  // ── 顶部导航与视图自动切换 ──
  function renderTopBar(state) {
    const mode = state.phase_mode;
    const dot = byId('hdr-dot');
    const pill = byId('hdr-mode-pill');
    byId('hdr-timer').textContent = state.progress?.total_elapsed_text || '00:00';

    const modeMeta = {
      idle: { text: '就绪', dot: '', badge: 'b-muted' },
      dry_run: { text: 'Dry-Run 预检', dot: '', badge: 'b-run' },
      pass1_running: { text: 'Pass 1 自动运行中', dot: 'run', badge: 'b-run' },
      awaiting_p2_selection: { text: '待 P2 人工选段', dot: 'wait', badge: 'b-warn' },
      pass2_running: { text: 'Pass 2~P4 运行中', dot: 'run', badge: 'b-run' },
      complete: { text: '全部完成', dot: 'ok', badge: 'b-ok' },
      failed: { text: '运行失败', dot: 'err', badge: 'b-err' },
    }[mode] || { text: mode, dot: '', badge: 'b-muted' };

    dot.className = `status-dot ${modeMeta.dot}`;
    pill.className = `badge ${modeMeta.badge}`;
    pill.textContent = modeMeta.text;

    const stages = state.progress?.stages || [];
    const doneSet = new Set(stages.filter((s) => s.status === 'done').map((s) => s.id));
    const pass1Done = ['demo_parse', 'video_marking', 'phase1'].every((id) => doneSet.has(id));
    const p2Done = mode === 'pass2_running' || mode === 'complete';

    const stepDefs = [
      { label: '0. 启动与预检', cls: (mode === 'idle' || mode === 'dry_run') ? 'active' : 'done' },
      { label: '1. Pass 1 预处理', cls: mode === 'pass1_running' ? 'active' : (pass1Done || p2Done) ? 'done' : '' },
      { label: '2. P2 人工选段', cls: mode === 'awaiting_p2_selection' ? 'human' : p2Done ? 'done' : '' },
      { label: '3. Pass 2~P4 生产', cls: mode === 'pass2_running' ? 'active' : mode === 'failed' ? 'fail' : mode === 'complete' ? 'done' : '' },
      { label: '4. 成片交付', cls: mode === 'complete' ? 'done' : '' },
    ];

    const nav = byId('flow-steps');
    nav.replaceChildren();
    stepDefs.forEach((step, idx) => {
      if (idx > 0) nav.append(el('span', '→', 'muted'));
      nav.append(el('span', step.label, `step-pill ${step.cls}`));
    });

    byId('btn-nav-setup').disabled = state.busy;
  }

  function applyPipelineSnapshot(next) {
    const prevMode = previousPhaseMode;
    pipelineState = next;
    previousPhaseMode = next.phase_mode;

    renderTopBar(next);

    const mode = next.phase_mode;
    const shell = byId('shell');
    shell.classList.toggle('wide', mode === 'awaiting_p2_selection');

    byId('view-setup').hidden = !(mode === 'idle' || mode === 'dry_run');
    byId('view-tui').hidden = !(mode === 'pass1_running' || mode === 'pass2_running' || mode === 'failed');
    byId('view-workbench').hidden = mode !== 'awaiting_p2_selection';
    byId('view-complete').hidden = mode !== 'complete';

    syncSetupControls(next);
    if (mode === 'idle' || mode === 'dry_run') {
      renderSetup(next);
    } else if (mode === 'pass1_running' || mode === 'pass2_running' || mode === 'failed') {
      renderTuiView(next);
    } else if (mode === 'awaiting_p2_selection') {
      syncWorkbenchRuns(next, prevMode !== 'awaiting_p2_selection');
    } else if (mode === 'complete') {
      renderCompleteView(next);
    }
  }

  // ── View 0: 启动与 Dry-Run ──
  function syncSetupControls(state) {
    const cfgSel = byId('setup-config');
    const prevCfg = cfgSel.value;
    cfgSel.replaceChildren();
    for (const cfg of state.configs || []) {
      const display = cfg.label && cfg.label !== cfg.id ? `${cfg.label} (${cfg.id})` : cfg.id;
      const opt = el('option', `${display} · ${cfg.path}`);
      opt.value = cfg.id;
      cfgSel.append(opt);
    }
    if (prevCfg && [...cfgSel.options].some((o) => o.value === prevCfg)) {
      cfgSel.value = prevCfg;
    } else if (state.config_id) {
      cfgSel.value = state.config_id;
    }

    const nameInput = byId('setup-run-name');
    if (!setupTouchedRunName && !nameInput.value && cfgSel.value) {
      nameInput.value = cfgSel.value;
    }

    const checksWrap = byId('setup-pass2-phases');
    if (!checksWrap.children.length) {
      const defaults = state.pass2_phases || {};
      for (const [key, labelText] of PASS2_PHASE_DEFS) {
        const lbl = el('label');
        const cb = el('input');
        cb.type = 'checkbox';
        cb.dataset.phaseKey = key;
        cb.checked = key in defaults ? Boolean(defaults[key]) : key === 'phase2_yolo';
        lbl.append(cb, ` ${labelText}`);
        checksWrap.append(lbl);
      }
    }
  }

  function renderSetup(state) {

    const hasConfigs = (state.configs || []).length > 0;
    byId('btn-start-full').disabled = state.busy || !hasConfigs;
    byId('btn-start-pass1').disabled = state.busy || !hasConfigs;
    byId('btn-start-single').disabled = state.busy || !hasConfigs;
    byId('btn-dry-run').disabled = state.busy || !hasConfigs;

    const existingBox = byId('setup-existing-box');
    const existingSel = byId('setup-existing-run');
    const runs = state.runs || [];
    existingBox.hidden = !runs.length;
    if (runs.length) {
      const prevRun = existingSel.value;
      existingSel.replaceChildren(...runs.map((name) => {
        const opt = el('option', name);
        opt.value = name;
        return opt;
      }));
      if (prevRun && runs.includes(prevRun)) existingSel.value = prevRun;
      else if (state.active_run_name && runs.includes(state.active_run_name)) existingSel.value = state.active_run_name;
    }

    renderDryRunCard(state.dry_run_report, state.stage_labels || {});
  }

  function renderDryRunCard(report, labels) {
    const card = byId('dry-run-card');
    if (!report) {
      card.hidden = true;
      card.replaceChildren();
      return;
    }
    card.hidden = false;
    card.replaceChildren();

    const valid = Boolean(report.config_valid);
    const hd = el('div', undefined, 'card-hd');
    hd.append(el('h2', 'Dry-Run 预检报告'));
    hd.append(el('span', valid ? '预检通过' : '预检失败', `badge ${valid ? 'b-ok' : 'b-err'}`));

    const enabled = (report.enabled_phases || []).map((k) => labels[k] || k).join(' · ') || '（无）';
    const meta = el('p', `已启用阶段：${enabled}`);
    const svc = (report.services_started || []).join(', ') || '（无）';
    const svcLine = el('p', `将启动的服务：${svc}`, 'muted');

    const table = el('table', undefined, 'dry-table');
    const thead = el('thead');
    const htr = el('tr');
    htr.append(el('th', '所需输入'), el('th', '路径'), el('th', '核对'));
    thead.append(htr);

    const tbody = el('tbody');
    for (const item of report.required_inputs || []) {
      const tr = el('tr');
      tr.append(
        el('td', item.name || '?'),
        el('td', item.path || '?', 'mono muted'),
      );
      const tdStatus = el('td');
      tdStatus.append(el('span', item.exists ? '✓ 存在' : '✗ 缺失', `badge ${item.exists ? 'b-ok' : 'b-err'}`));
      tr.append(tdStatus);
      tbody.append(tr);
    }
    if (!(report.required_inputs || []).length) {
      const tr = el('tr');
      const td = el('td', '（无必需输入项）', 'muted');
      td.colSpan = 3;
      tr.append(td);
      tbody.append(tr);
    }
    table.append(thead, tbody);

    card.append(hd, meta, svcLine, table);

    if ((report.material_warnings || []).length) {
      const warnBox = el('div', `素材提示：${report.material_warnings.join('；')}`, 'alert warn');
      warnBox.style.marginTop = '12px';
      card.append(warnBox);
    }
    if ((report.errors || []).length) {
      const errBox = el('div', `错误：${report.errors.join('；')}`, 'alert err');
      errBox.style.marginTop = '12px';
      card.append(errBox);
    }
  }

  // ── View 1 & View 3 共用进度表与产物渲染 ──
  function stageProgressInfo(st) {
    if (st.status === 'done') return { pct: 100, cls: 'done', text: `✓ 完成 ${st.elapsed_text}`, badge: 'b-ok' };
    if (st.status === 'failed') return { pct: 100, cls: 'failed', text: `✗ 失败 ${st.elapsed_text}`, badge: 'b-err' };
    if (st.status === 'canceled') return { pct: 0, cls: 'canceled', text: '⊘ 未执行/已取消', badge: 'b-warn' };
    if (st.status === 'running') {
      if (st.total === 0) {
        return { pct: 100, cls: 'running', text: `⟳ 无工作单元，校验中 ${st.elapsed_text}`, badge: 'b-run' };
      }
      if (typeof st.total === 'number' && typeof st.completed === 'number' && st.total > 0) {
        const pct = Math.min(100, Math.round((st.completed * 100) / st.total));
        const unit = st.unit ? ` ${st.unit}` : '';
        if (st.completed === st.total) {
          return { pct: 100, cls: 'running', text: `⟳ ${st.completed}/${st.total}${unit} 校验/提交中`, badge: 'b-run' };
        }
        return { pct, cls: 'running', text: `⟳ ${st.completed}/${st.total}${unit} ${st.elapsed_text}`, badge: 'b-run' };
      }
      return { pct: 0, cls: 'indet', text: `⟳ 运行中 ${st.elapsed_text}`, badge: 'b-run' };
    }
    return { pct: 0, cls: 'done', text: '○ 等待', badge: 'b-muted' };
  }

  function renderStageRows(tbody, stages) {
    tbody.replaceChildren();
    if (!stages.length) {
      const tr = el('tr');
      const td = el('td', '（无已启用阶段）', 'muted');
      td.colSpan = 3;
      tr.append(td);
      tbody.append(tr);
      return;
    }
    for (const st of stages) {
      const info = stageProgressInfo(st);
      const tr = el('tr');

      const tdName = el('td');
      tdName.append(el('strong', st.label || st.id));
      if (st.detail) tdName.append(el('div', st.detail, 'mono muted'));

      const tdBar = el('td');
      const track = el('div', undefined, 'bar-track');
      const fill = el('div', undefined, `bar-fill ${info.cls}`);
      if (info.cls !== 'indet') fill.style.width = `${info.pct}%`;
      track.append(fill);
      tdBar.append(track);

      const tdStatus = el('td');
      tdStatus.style.textAlign = 'right';
      tdStatus.append(el('span', info.text, `badge ${info.badge} mono`));

      tr.append(tdName, tdBar, tdStatus);
      tbody.append(tr);
    }
  }

  function renderTuiView(state) {
    const progress = state.progress || { stages: [], total_elapsed_text: '00:00' };
    const isPass1 = state.phase_mode === 'pass1_running';
    const isFailed = state.phase_mode === 'failed';
    const result = state.result || {};

    byId('tui-title').textContent = isFailed
      ? '流水线运行失败'
      : isPass1
      ? 'Pass 1 自动运行中 · 完成后将自动进入 P2 人工选段'
      : 'Pass 2 ~ P4 自动运行中 · 正在执行对轴与生产';
    byId('tui-subtitle').textContent = `配置: ${state.config_id || '-'} · 场次: ${state.active_run_name || '-'} · run_id: ${result.run_id || '运行中'}`;
    byId('tui-elapsed').textContent = `总耗时 ${progress.total_elapsed_text}`;
    byId('btn-tui-back-setup').hidden = state.busy;

    const alertBox = byId('tui-alert');
    if (isFailed) {
      const stageKey = result.failed_stage || progress.error?.stage || '?';
      const stageName = (state.stage_labels || {})[stageKey] || stageKey;
      const errMsg = result.error || progress.error?.message || '未知错误';
      const checkpoints = (result.checkpointed_stages || []).map((k) => (state.stage_labels || {})[k] || k).join(' · ') || '（无）';
      alertBox.hidden = false;
      alertBox.className = 'alert err';
      alertBox.replaceChildren(
        el('strong', `失败阶段：${stageName}`),
        el('div', errMsg, 'mono'),
        el('div', `已保留上游 checkpoint：${checkpoints}${result.error_dir ? ` · 诊断目录：${result.error_dir}` : ''}`, 'muted')
      );
      if (state.active_run_name) {
        const retryP2 = btn('前往 P2 选段调整后重跑', async () => {
          await requestJson('/api/pipeline/open-p2', { run_name: state.active_run_name }).then(applyPipelineSnapshot);
        });
        retryP2.style.marginTop = '8px';
        alertBox.append(retryP2);
      }
    } else if (isPass1) {
      alertBox.hidden = false;
      alertBox.className = 'alert warn';
      alertBox.textContent = 'Pass 1 完成后页面将自动切换到「P2 人工选段工作台」；若你在本地另行查看终端，进度完全同步。';
    } else {
      alertBox.hidden = true;
    }

    renderStageRows(byId('tui-stages-body'), progress.stages || []);

    const artWrap = byId('tui-artifacts');
    artWrap.replaceChildren();
    let artCount = 0;
    for (const st of progress.stages || []) {
      if (st.status === 'running') {
        const row = el('div', undefined, 'artifact-row');
        row.append(el('strong', `⟳ ${st.label}`), el('span', '进行中…', 'muted'));
        artWrap.append(row);
        artCount += 1;
      } else if (st.status === 'done' || st.status === 'failed') {
        const row = el('div', undefined, 'artifact-row');
        const mark = st.status === 'done' ? '✓' : '✗';
        const txt = (st.artifacts || []).length ? st.artifacts.join(' · ') : '（无产物）';
        row.append(el('strong', `${mark} ${st.label}`), el('span', txt, 'mono muted'));
        artWrap.append(row);
        artCount += 1;
      }
    }
    if (!artCount) artWrap.append(el('div', '（尚无产物）', 'muted'));

    const logsWrap = byId('tui-logs');
    const wasAtBottom = logsWrap.scrollHeight - logsWrap.scrollTop - logsWrap.clientHeight < 24;
    logsWrap.replaceChildren(...(state.logs || []).map((line) => el('div', line)));
    if (wasAtBottom) logsWrap.scrollTop = logsWrap.scrollHeight;
  }

  // ── View 3: 完成与成片交付 ──
  function renderCompleteView(state) {
    const res = state.result || {};
    const labels = state.stage_labels || {};
    byId('done-meta').textContent = `run_id: ${res.run_id || '?'} · 总耗时 ${state.progress?.total_elapsed_text || '00:00'}`;

    const summary = byId('done-summary-alert');
    const publishable = res.publishable !== false;
    summary.className = publishable ? 'alert ok' : 'alert warn';
    const doneStages = (res.checkpointed_stages || res.enabled_phases || []).map((k) => labels[k] || k).join(' · ') || '（无）';
    summary.replaceChildren(
      el('strong', publishable ? '全部阶段已完成（publishable = true）' : '阶段已完成，但标记为不可发布（publishable = false）'),
      el('div', `已完成 checkpoint：${doneStages}`, 'muted')
    );

    byId('btn-done-back-p2').hidden = !state.active_run_name;
    renderStageRows(byId('done-stages-body'), state.progress?.stages || []);

    const outputs = state.media_outputs || [];
    const mediaSec = byId('done-media-section');
    const grid = byId('done-media-grid');
    mediaSec.hidden = !outputs.length;
    grid.replaceChildren();
    for (const item of outputs) {
      const card = el('div', undefined, 'delivery-card');
      const hd = el('div');
      hd.style.display = 'flex';
      hd.style.justifyContent = 'space-between';
      hd.append(el('strong', item.name, 'mono'), el('span', item.size_text, 'badge b-ok mono'));

      const rowActions = el('div', undefined, 'toolbar');
      const watchBtn = btn('网页预览', () => {
        const box = byId('done-player-box');
        const player = byId('delivery-video');
        byId('done-player-label').textContent = `正在预览：${item.name}（${item.size_text}）`;
        player.src = item.url;
        box.hidden = false;
        player.play().catch(() => {});
      });
      const dl = el('a', '下载', 'link-btn');
      dl.href = item.url;
      dl.download = item.name;
      rowActions.append(watchBtn, dl);

      card.append(hd, rowActions);
      grid.append(card);
    }
  }

  // ── View 2: P2 人工选段工作台（严格沿用 /api/runs/* 合同）──
  function setWbBusy(value) {
    wbBusy = value;
    runsSelect.disabled = value;
    byId('parts').inert = value;
    byId('selection-tools').disabled = value;
    byId('clip-tools').disabled = value || !previewId;
  }

  function syncWorkbenchRuns(state, forceOpen) {
    const runs = state.runs || [];
    const prevRun = runName;
    runsSelect.replaceChildren(...runs.map((name) => el('option', name)));
    for (const opt of runsSelect.options) opt.value = opt.textContent;

    const target = (state.active_run_name && runs.includes(state.active_run_name))
      ? state.active_run_name
      : runs[0];

    const hasConfigs = (state.configs || []).length > 0;
    byId('submit-and-continue').hidden = !hasConfigs;
    byId('wb-gate-sub').textContent = hasConfigs
      ? '请预览异常片段、标记多切点拆分并定好局号；点击「提交清单并继续自动运行」将无缝衔接 Pass 2~P4。'
      : '请勾选与排好局号后提交 P2 清单（*.p2-selection.json）。';

    if (!target) {
      byId('workspace').hidden = true;
      wbMessage('当前还没有可排段的 P1 粗切片运行，请先从「启动与预检」运行 Pass 1。', true);
      return;
    }

    runsSelect.value = target;
    if (forceOpen || target !== prevRun || !snapshot) {
      loadRun(target);
    }
  }

  async function loadRun(name) {
    setWbBusy(true);
    const previous = runName;
    runName = name;
    try {
      const loaded = await requestJson(runEndpoint());
      markedCuts.clear();
      clearPreview();
      video.removeAttribute('src');
      video.load();
      thumbnails.clear();
      snapshot = loaded;
      byId('source').textContent = `${loaded.video_name} · ${loaded.p1_path}`;
      byId('workspace').hidden = false;
      renderWorkbench();
      wbMessage(loaded.state.revision ? '已载入保存的草稿，可继续筛选异常片段与排号。' : '请选择要纳入的片段，并填写首个对局的局号。');
    } catch (error) {
      runName = previous;
      if (previous) runsSelect.value = previous;
      wbMessage(error.message, true);
    } finally {
      setWbBusy(false);
    }
  }

  async function saveWorkbench(resource, changes, afterSave) {
    if (wbBusy || !snapshot) return false;
    setWbBusy(true);
    try {
      snapshot = await requestJson(runEndpoint(resource), { ...changes, revision: snapshot.state.revision });
      if (afterSave) afterSave();
      renderWorkbench();
      wbMessage(resource === '/submit' ? 'P2 清单已提交，可下载 JSON 或继续执行 Pass 2。' : '草稿已保存。');
      return true;
    } catch (error) {
      wbMessage(`操作未确认：${error.message}`, true);
      if (changes.action === 'toggle') renderWorkbench();
      return false;
    } finally {
      setWbBusy(false);
    }
  }

  function editWorkbench(action, fields, afterSave) {
    return saveWorkbench('/edit', { action, ...fields }, afterSave);
  }

  function roundNumber(state, group, index) {
    if (group.round_no !== null) return group.round_no;
    return state.start_round_no === null ? null : state.start_round_no + index;
  }

  function roundLabel(number) {
    return number === null ? '待定局号' : `第 ${number} 局`;
  }

  function renderParts(state, exportCurrent) {
    const selected = new Map();
    state.groups.forEach((group, index) => {
      for (const id of group.parts) {
        const corrected = /\D/.test(id) || group.round_no !== null || group.parts.length > 1;
        const review = exportCurrent
          ? (corrected ? '已接受 · 人工修正' : '已接受')
          : (corrected ? '已修正 · 待提交' : '待接受');
        selected.set(id, `${roundLabel(roundNumber(state, group, index))} · ${review}`);
      }
    });

    const ordered = Object.entries(state.parts).sort(
      (a, b) => a[1].start_sec - b[1].start_sec || a[1].end_sec - b[1].end_sec
    );

    let outlierCount = 0;
    for (const [, part] of ordered) {
      if (durationKind(part).kind !== 'normal') outlierCount += 1;
    }
    byId('flt-outliers').textContent = `异常时长 (${outlierCount})`;
    byId('flt-all').className = partFilter === 'all' ? 'btn-primary' : '';
    byId('flt-outliers').className = partFilter === 'outliers' ? 'btn-amber' : '';

    const list = byId('parts');
    const previousScroll = list.scrollTop;
    const rows = document.createDocumentFragment();

    for (const [id, part] of ordered) {
      const dur = durationKind(part);
      if (partFilter === 'outliers' && dur.kind === 'normal') continue;

      const row = el('article');
      row.className = 'part';
      if (dur.kind === 'short') row.classList.add('dur-short');
      else if (dur.kind === 'long') row.classList.add('dur-long');
      if (id === previewId) row.classList.add('active');
      row.dataset.part = id;

      const previewBtn = btn('', () => showPreview(id), false, 'thumbnail');
      previewBtn.setAttribute('aria-label', `预览片段 ${id} 的缩略图`);
      let thumb = thumbnails.get(id);
      if (!thumb) {
        thumb = el('img');
        thumb.alt = `片段 ${id} 缩略图`;
        thumb.loading = 'lazy';
        thumb.width = 136;
        thumb.height = 76;
        thumb.src = runEndpoint(`/thumbnail/${id}`);
        thumbnails.set(id, thumb);
      }
      previewBtn.append(thumb);

      const summary = el('div', undefined, 'part-body');
      const headLine = el('div');
      headLine.style.display = 'flex';
      headLine.style.justifyContent = 'space-between';
      headLine.style.alignItems = 'center';
      headLine.style.gap = '6px';

      const label = el('label');
      label.style.cursor = 'pointer';
      const checkbox = el('input');
      checkbox.type = 'checkbox';
      checkbox.checked = selected.has(id);
      checkbox.addEventListener('change', () => editWorkbench('toggle', { part_id: id }));
      label.append(checkbox, ` 纳入片段 ${id}`);

      const durBadge = el('span', `${dur.label} ${seconds(part.end_sec - part.start_sec)}s`, `badge ${dur.cls} mono`);
      headLine.append(label, durBadge);

      summary.append(
        headLine,
        el('div', intervalText(part), 'mono muted'),
        el('div', selected.get(id) || (/\D/.test(id) ? '未纳入 · 已拆分' : '未纳入 · 未核验'), selected.has(id) ? '' : 'muted'),
        btn('预览 / 拆分', () => showPreview(id))
      );

      row.append(previewBtn, summary);
      rows.append(row);
    }

    list.replaceChildren(rows);
    list.scrollTop = previousScroll;
    for (const id of thumbnails.keys()) {
      if (!state.parts[id]) thumbnails.delete(id);
    }
  }

  function renderGroups(state) {
    const list = byId('groups');
    list.replaceChildren();
    byId('start-round').value = state.start_round_no ?? '';
    byId('sort-time').disabled = state.groups.length < 2;

    for (const [index, group] of state.groups.entries()) {
      const number = roundNumber(state, group, index);
      const row = el('li', undefined, 'group');
      row.dataset.group = group.id;

      const head = el('div');
      head.style.display = 'flex';
      head.style.justifyContent = 'space-between';
      head.style.alignItems = 'center';
      head.append(el('strong', roundLabel(number)));
      const moveBox = el('div', undefined, 'toolbar');
      moveBox.append(
        btn('上移', () => editWorkbench('move', { group_id: group.id, direction: -1 }), index === 0),
        btn('下移', () => editWorkbench('move', { group_id: group.id, direction: 1 }), index === state.groups.length - 1)
      );
      head.append(moveBox);
      row.append(head);

      const partsUl = el('ul', undefined, 'group-parts');
      for (const partId of group.parts) {
        const partItem = el('li', undefined, 'group-part-chip');
        partItem.append(
          btn(`片段 ${partId}`, () => showPreview(partId)),
          el('span', intervalText(state.parts[partId]), 'mono muted')
        );
        if (group.parts.length > 1) {
          partItem.append(btn('移出并单列为一局', () => editWorkbench('detach', { part_id: partId })));
        }
        partsUl.append(partItem);
      }
      row.append(partsUl);

      const actionRow = el('div', undefined, 'toolbar');
      const renameForm = el('form', undefined, 'toolbar');
      const numInput = el('input');
      numInput.type = 'number';
      numInput.min = '1';
      numInput.max = '999999';
      numInput.step = '1';
      numInput.className = 'short-num';
      numInput.value = group.round_no ?? '';
      numInput.placeholder = number ?? '自动';
      const saveNum = el('button', '保存局号');
      saveNum.type = 'submit';
      renameForm.append(el('label', '改号 '), numInput, saveNum);
      renameForm.addEventListener('submit', (event) => {
        event.preventDefault();
        editWorkbench('rename', {
          group_id: group.id,
          round_no: numInput.value === '' ? null : numInput.valueAsNumber,
        });
      });
      actionRow.append(renameForm);

      if (state.groups.length > 1) {
        const target = el('select');
        target.setAttribute('aria-label', `合并目标 ${group.id}`);
        const placeholder = el('option', '选择合并目标…');
        placeholder.value = '';
        target.append(placeholder);
        state.groups.forEach((other, oi) => {
          if (other === group) return;
          const opt = el('option', `${roundLabel(roundNumber(state, other, oi))} · 片段 ${other.parts.join('、')}`);
          opt.value = other.id;
          target.append(opt);
        });
        const applyMerge = btn('合并到所选局', () => editWorkbench('merge', { group_id: group.id, target_id: target.value }), true);
        target.addEventListener('change', () => { applyMerge.disabled = !target.value; });
        actionRow.append(target, applyMerge);
      }

      row.append(actionRow);
      list.append(row);
    }
  }

  function renderWorkbench() {
    if (!snapshot) return;
    const { state, submitted, export_current: exportCurrent } = snapshot;
    for (const id of markedCuts.keys()) {
      if (!state.parts[id]) markedCuts.delete(id);
    }
    if (previewId && !state.parts[previewId]) clearPreview();

    byId('parts-heading').textContent = `P1 粗片段（${Object.keys(state.parts).length} 段）`;
    renderParts(state, exportCurrent);
    renderGroups(state);

    const download = byId('download');
    download.hidden = !submitted;
    download.href = runEndpoint('/download');

    const exportState = byId('export-state');
    if (!submitted) {
      exportState.textContent = '尚未提交清单';
      exportState.className = 'badge b-muted';
    } else if (exportCurrent) {
      exportState.textContent = '已提交当前清单';
      exportState.className = 'badge b-ok';
    } else {
      exportState.textContent = '草稿已更新 · 待重新提交';
      exportState.className = 'badge b-warn';
    }

    const canSubmit = Boolean(state.groups.length && state.start_round_no !== null);
    byId('submit').disabled = !canSubmit;
    byId('submit-and-continue').disabled = !canSubmit;
  }

  function clearPreview() {
    previewId = null;
    pendingSeek = null;
    video.pause();
    byId('preview-title').textContent = '点击左侧片段缩略图或「预览 / 拆分」。';
    byId('preview-dur-badge').hidden = true;
    byId('clip-range-text').textContent = '';
    byId('cut').value = '';
    byId('playhead').value = '--';
    byId('ruler-fill').style.width = '0%';
    byId('ruler-head').style.left = '0%';
    byId('ruler-pins').replaceChildren();
    renderCuts();
    byId('clip-tools').disabled = true;
  }

  function seek(time) {
    pendingSeek = time;
    if (video.readyState < HTMLMediaElement.HAVE_METADATA) return;
    video.currentTime = pendingSeek;
    pendingSeek = null;
    updatePlayhead();
  }

  function showPreview(partId) {
    const part = snapshot.state.parts[partId];
    if (!part) return;
    previewId = partId;
    video.pause();
    byId('preview-title').textContent = `片段 ${partId} · ${intervalText(part)}`;
    byId('clip-range-text').textContent = `${seconds(part.start_sec)}s – ${seconds(part.end_sec)}s`;

    const dur = durationKind(part);
    const badge = byId('preview-dur-badge');
    badge.hidden = false;
    badge.className = `badge ${dur.cls} mono`;
    badge.textContent = `${dur.label} ${seconds(part.end_sec - part.start_sec)}s`;

    const position = byId('clip-position');
    position.min = part.start_sec;
    position.max = part.end_sec;
    position.value = part.start_sec;
    byId('playhead').value = `${seconds(part.start_sec)} 秒`;
    byId('cut').value = '';
    renderCuts();
    byId('clip-tools').disabled = wbBusy;

    for (const row of byId('parts').children) {
      row.classList.toggle('active', row.dataset.part === previewId);
    }

    if (!video.hasAttribute('src')) {
      video.src = runEndpoint('/video');
      video.load();
    }
    seek(part.start_sec);
  }

  function updatePlayhead() {
    if (!previewId || pendingSeek !== null || !snapshot?.state?.parts?.[previewId]) return;
    const { start_sec: startSec, end_sec: endSec } = snapshot.state.parts[previewId];
    const current = video.currentTime;
    if (!video.seeking && current >= endSec) {
      video.pause();
      if (current > endSec) video.currentTime = endSec;
    } else if (!video.seeking && current < startSec) {
      video.currentTime = startSec;
    }
    const clipped = Math.min(endSec, Math.max(startSec, current));
    const span = Math.max(0.001, endSec - startSec);
    const pct = Math.min(100, Math.max(0, ((clipped - startSec) * 100) / span));
    byId('clip-position').value = clipped;
    byId('playhead').value = `${seconds(clipped)} 秒`;
    byId('ruler-fill').style.width = `${pct}%`;
    byId('ruler-head').style.left = `${pct}%`;
  }

  function renderCuts() {
    const cuts = markedCuts.get(previewId) || [];
    const list = byId('cut-points');
    const pins = byId('ruler-pins');
    list.replaceChildren();
    pins.replaceChildren();

    const part = previewId && snapshot?.state?.parts?.[previewId];
    const span = part ? Math.max(0.001, part.end_sec - part.start_sec) : 1;

    for (const time of cuts) {
      const chip = el('li', undefined, 'cut-chip mono');
      chip.append(
        btn(`${time}s`, () => { video.pause(); seek(time); }),
        btn('×', () => {
          markedCuts.set(previewId, cuts.filter((c) => c !== time));
          renderCuts();
        })
      );
      list.append(chip);

      if (part) {
        const pin = el('div', undefined, 'ruler-pin');
        pin.style.left = `${((time - part.start_sec) * 100) / span}%`;
        pin.title = `切点 ${time}s（点击跳转预览）`;
        pin.dataset.seekCut = String(time);
        pins.append(pin);
      }
    }

    byId('cut-summary').textContent = cuts.length
      ? `已标记 ${cuts.length} 个切点，将拆成 ${cuts.length + 1} 段。`
      : '拖动视频或在下方点击时间轨标尺，标记需要拆分的时间点。';
    byId('finish-split').disabled = !cuts.length;
  }

  function addCut(time) {
    if (wbBusy || !previewId) return;
    const part = snapshot.state.parts[previewId];
    if (!Number.isFinite(time) || time <= part.start_sec || time >= part.end_sec) {
      wbMessage('切点必须在片段起止时间之间。', true);
      return;
    }
    const cuts = markedCuts.get(previewId) || [];
    if (cuts.includes(time)) {
      wbMessage('此时间已标记为切点。', true);
      return;
    }
    markedCuts.set(previewId, [...cuts, time].sort((a, b) => a - b));
    byId('cut').value = '';
    renderCuts();
    wbMessage('切点已标记。点击「完成拆分」生成子片段。');
  }

  // ── 事件绑定 ──
  video.addEventListener('loadedmetadata', () => {
    if (pendingSeek !== null) seek(pendingSeek);
  });
  video.addEventListener('timeupdate', updatePlayhead);
  video.addEventListener('seeked', updatePlayhead);
  video.addEventListener('play', () => {
    if (!previewId) return;
    const part = snapshot.state.parts[previewId];
    if (part && video.currentTime >= part.end_sec) seek(part.start_sec);
  });
  video.addEventListener('error', () => {
    wbMessage('源视频无法播放，请检查视频文件和浏览器支持的编码。', true);
  });

  byId('timeline-ruler').addEventListener('click', (event) => {
    if (!previewId || wbBusy || !snapshot?.state?.parts?.[previewId]) return;
    if (event.target.dataset.seekCut) {
      video.pause();
      seek(Number(event.target.dataset.seekCut));
      return;
    }
    const part = snapshot.state.parts[previewId];
    const rect = event.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    seek(part.start_sec + ratio * (part.end_sec - part.start_sec));
  });

  byId('flt-all').addEventListener('click', () => {
    partFilter = 'all';
    renderWorkbench();
  });
  byId('flt-outliers').addEventListener('click', () => {
    partFilter = 'outliers';
    renderWorkbench();
  });

  byId('seek-start').addEventListener('click', () => seek(snapshot.state.parts[previewId].start_sec));
  byId('use-playhead').addEventListener('click', () => {
    if (video.readyState < HTMLMediaElement.HAVE_METADATA || video.seeking) {
      wbMessage('播放器正在定位，请稍候。', true);
      return;
    }
    video.pause();
    addCut(seconds(video.currentTime));
  });
  byId('split-form').addEventListener('submit', (event) => {
    event.preventDefault();
    addCut(byId('cut').valueAsNumber);
  });
  byId('finish-split').addEventListener('click', () => {
    const cuts = markedCuts.get(previewId);
    if (cuts?.length) editWorkbench('split', { part_id: previewId, cuts_sec: cuts });
  });
  byId('start-form').addEventListener('submit', (event) => {
    event.preventDefault();
    editWorkbench('start', { round_no: byId('start-round').valueAsNumber });
  });
  byId('sort-time').addEventListener('click', () => editWorkbench('time_order'));
  byId('submit').addEventListener('click', () => saveWorkbench('/submit', {}));
  runsSelect.addEventListener('change', () => loadRun(runsSelect.value));

  byId('submit-and-continue').addEventListener('click', async () => {
    setGlobalNotice('');
    if (!snapshot) return;
    if (!snapshot.submitted || !snapshot.export_current) {
      const ok = await saveWorkbench('/submit', {});
      if (!ok) return;
    }
    try {
      const next = await requestJson('/api/pipeline/continue', {
        run_name: runName,
        config_id: byId('setup-config').value || pipelineState?.config_id,
        pass2_phases: collectSelectedPass2Phases(),
        turbo: byId('setup-turbo').checked,
      });
      applyPipelineSnapshot(next);
    } catch (error) {
      wbMessage(error.message, true);
    }
  });

  function collectSelectedPass2Phases() {
    const boxes = byId('setup-pass2-phases').querySelectorAll('input[data-phase-key]');
    if (!boxes.length) return null;
    const result = {};
    boxes.forEach((cb) => {
      result[cb.dataset.phaseKey] = cb.checked;
    });
    return result;
  }

  byId('setup-config').addEventListener('change', (event) => {
    if (!setupTouchedRunName) byId('setup-run-name').value = event.target.value;
  });
  byId('setup-run-name').addEventListener('input', () => {
    setupTouchedRunName = true;
  });

  async function launchPipeline(runMode) {
    setGlobalNotice('');
    try {
      const next = await requestJson('/api/pipeline/start', {
        config_id: byId('setup-config').value,
        run_name: byId('setup-run-name').value.trim() || byId('setup-config').value,
        run_mode: runMode,
        pass2_phases: collectSelectedPass2Phases(),
        turbo: byId('setup-turbo').checked,
      });
      applyPipelineSnapshot(next);
    } catch (error) {
      setGlobalNotice(error.message, true);
    }
  }

  byId('btn-start-full').addEventListener('click', () => launchPipeline('full'));
  byId('btn-start-pass1').addEventListener('click', () => launchPipeline('pass1'));
  byId('btn-start-single').addEventListener('click', () => launchPipeline('single'));
  byId('btn-dry-run').addEventListener('click', async () => {
    setGlobalNotice('');
    try {
      const next = await requestJson('/api/pipeline/dry-run', {
        config_id: byId('setup-config').value,
        run_mode: 'full',
      });
      applyPipelineSnapshot(next);
    } catch (error) {
      setGlobalNotice(error.message, true);
    }
  });

  byId('btn-open-existing-p2').addEventListener('click', async () => {
    setGlobalNotice('');
    try {
      const next = await requestJson('/api/pipeline/open-p2', {
        run_name: byId('setup-existing-run').value,
      });
      applyPipelineSnapshot(next);
    } catch (error) {
      setGlobalNotice(error.message, true);
    }
  });

  async function returnToSetup() {
    setGlobalNotice('');
    try {
      const next = await requestJson('/api/pipeline/reset', {});
      applyPipelineSnapshot(next);
    } catch (error) {
      setGlobalNotice(error.message, true);
    }
  }

  byId('btn-nav-setup').addEventListener('click', returnToSetup);
  byId('btn-tui-back-setup').addEventListener('click', returnToSetup);
  byId('btn-done-new').addEventListener('click', returnToSetup);
  byId('btn-done-back-p2').addEventListener('click', async () => {
    try {
      const next = await requestJson('/api/pipeline/open-p2', { run_name: pipelineState?.active_run_name });
      applyPipelineSnapshot(next);
    } catch (error) {
      setGlobalNotice(error.message, true);
    }
  });

  // ── 滑出式管线配置抽屉 ──
  function closeDrawer() {
    byId('config-drawer-backdrop').hidden = true;
  }

  byId('btn-open-drawer').addEventListener('click', () => {
    byId('config-drawer-backdrop').hidden = false;
    if (!drawerEditor && typeof window.mountConfigEditor === 'function') {
      drawerEditor = window.mountConfigEditor(byId('drawer-config-root'), {
        compact: true,
        initialConfig: byId('setup-config').value || '',
        onSaved: async () => {
          const refreshed = await requestJson('/api/pipeline/state');
          applyPipelineSnapshot(refreshed);
        },
      });
    } else if (drawerEditor) {
      const activeCfg = byId('setup-config').value;
      if (activeCfg) drawerEditor.selectConfig(activeCfg);
    }
  });
  byId('btn-close-drawer').addEventListener('click', closeDrawer);
  byId('config-drawer-backdrop').addEventListener('click', (event) => {
    if (event.target.id === 'config-drawer-backdrop') closeDrawer();
  });

  // ── 初始化：载入快照并订阅 SSE ──
  function connectEvents() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource('/api/pipeline/events');
    eventSource.onmessage = (event) => {
      try {
        const next = JSON.parse(event.data);
        applyPipelineSnapshot(next);
      } catch (_) {}
    };
  }

  async function init() {
    try {
      const initial = await requestJson('/api/pipeline/state');
      applyPipelineSnapshot(initial);
      connectEvents();
    } catch (error) {
      setGlobalNotice(`无法连接工作台服务：${error.message}`, true);
    }
  }

  init();
})();
