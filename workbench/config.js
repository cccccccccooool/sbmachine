'use strict';

(function (global) {
  const TYPE_LABELS = {
    null: '空值',
    text: '文本',
    bool: '开关',
    int: '整数',
    float: '小数',
  };
  let instanceSeq = 0;

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  async function requestJson(url, body) {
    const response = await fetch(url, body ? {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    } : {});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  }

  function normalizeSchemaPath(path) {
    return String(path || '').replace(/\.\[\d+\]/g, '.*');
  }

  function splitComment(comment) {
    if (!comment) return { title: '', extra: '' };
    const lines = String(comment).split('\n').map((s) => s.trim()).filter(Boolean);
    if (!lines.length) return { title: '', extra: '' };
    if (lines.length === 1) {
      const first = lines[0];
      const colonIdx = first.indexOf('：');
      if (colonIdx > 0 && colonIdx <= 28) {
        return {
          title: first.slice(0, colonIdx).trim(),
          extra: first.slice(colonIdx + 1).trim(),
        };
      }
      return { title: first, extra: '' };
    }
    return {
      title: lines[0],
      extra: lines.slice(1).join(' '),
    };
  }

  function countScalars(node) {
    if (!node) return 0;
    if (node.kind === 'map') {
      return node.children.reduce((acc, item) => acc + countScalars(item.node), 0);
    }
    if (node.kind === 'list') {
      return node.children.reduce((acc, item) => acc + countScalars(item), 0);
    }
    return 1;
  }

  function mountConfigEditor(container, options = {}) {
    if (!container) return null;
    instanceSeq += 1;
    const uid = `cfg-${instanceSeq}`;
    const compact = Boolean(options.compact);
    const onSaved = typeof options.onSaved === 'function' ? options.onSaved : null;
    const initialConfig = typeof options.initialConfig === 'string' ? options.initialConfig : '';

    const changes = new Map();
    const originalsById = new Map();
    const bindingsById = new Map();
    const featuredIds = new Set();

    let modelOptions = [];
    let uiSchema = { config_labels: {}, featured_groups: [], featured_fields: [], sections: {}, fields: {} };
    let loaded = '';
    let revision = '';
    let busy = false;
    let activeFilter = '';
    let preFilterState = null;

    container.replaceChildren();

    const form = el('form', undefined, 'cfg-form');
    const toolbar = el('div', undefined, 'cfg-toolbar');

    const row1 = el('div', undefined, 'cfg-toolbar-row');
    const fileLabel = el('label', '配置文件', 'cfg-file-label');
    const fileSelect = el('select');
    fileSelect.disabled = true;
    fileLabel.append(fileSelect);

    const searchInput = el('input');
    searchInput.type = 'search';
    searchInput.placeholder = '搜索中文名、说明或字段名（自动展开匹配项）…';
    searchInput.setAttribute('aria-label', '搜索配置项');

    const reloadBtn = el('button', '重新载入');
    reloadBtn.type = 'button';
    reloadBtn.disabled = true;

    const saveBtn = el('button', '保存配置');
    saveBtn.type = 'submit';
    saveBtn.disabled = true;

    row1.append(fileLabel, searchInput, reloadBtn, saveBtn);

    const status = el('p', undefined, 'cfg-status');
    status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');

    toolbar.append(row1, status);

    const emptySearchBox = el('div', '', 'cfg-empty-search');
    emptySearchBox.hidden = true;

    const featuredCard = el('section', undefined, 'cfg-featured-card');
    featuredCard.setAttribute('aria-label', '常用关键配置');

    const advancedShell = el('details', undefined, 'cfg-advanced-shell');
    advancedShell.open = false;

    const advancedSummary = el('summary', undefined, 'cfg-advanced-summary');
    const advLeft = el('div', undefined, 'cfg-advanced-summary-left');
    advLeft.append(el('span', '▸', 'cfg-caret'));
    const advTitleWrap = el('div');
    const advTitle = el('div', '高级配置（全部参数）', 'cfg-advanced-title');
    const advDesc = el('div', '包含阶段开关、模型与设备、算法阈值与底层调参，平时保持收起按需展开', 'cfg-advanced-desc');
    advTitleWrap.append(advTitle, advDesc);
    advLeft.append(advTitleWrap);

    const advBadges = el('div', undefined, 'cfg-advanced-badges');
    const advCountPill = el('span', '', 'cfg-pill');
    const advDirtyPill = el('span', '', 'cfg-pill accent');
    advDirtyPill.hidden = true;
    advBadges.append(advCountPill, advDirtyPill);
    advancedSummary.append(advLeft, advBadges);

    const advancedBody = el('div', undefined, 'cfg-advanced-body');
    const advancedBar = el('div', undefined, 'cfg-advanced-bar');
    advancedBar.append(el('span', '各分组默认收起，点击左侧目录或分组标题展开编辑；与上方常用配置实时同步。', 'cfg-advanced-hint'));
    const miniActions = el('div', undefined, 'cfg-mini-actions');
    const expandAllBtn = el('button', '展开全部分组', 'cfg-mini-btn');
    expandAllBtn.type = 'button';
    const collapseAllBtn = el('button', '收起全部分组', 'cfg-mini-btn');
    collapseAllBtn.type = 'button';
    miniActions.append(expandAllBtn, collapseAllBtn);
    advancedBar.append(miniActions);

    const shell = el('div', undefined, compact ? 'cfg-shell compact' : 'cfg-shell');
    const toc = el('nav', undefined, 'cfg-toc');
    toc.setAttribute('aria-label', '高级配置分组目录');
    const fieldsWrap = el('div', undefined, 'cfg-fields-wrap');
    shell.append(toc, fieldsWrap);

    advancedBody.append(advancedBar, shell);
    advancedShell.append(advancedSummary, advancedBody);

    const datalistsWrap = el('div');
    const pathDatalist = el('datalist');
    pathDatalist.id = `${uid}-path-options`;
    const modelDatalist = el('datalist');
    modelDatalist.id = `${uid}-model-options`;
    datalistsWrap.append(pathDatalist, modelDatalist);

    form.append(toolbar, emptySearchBox, featuredCard, advancedShell);
    container.append(form, datalistsWrap);

    function report(message, isError = false) {
      status.textContent = message;
      status.classList.toggle('error', isError);
    }

    function lookupFieldSchema(fullKey) {
      const fieldsMap = uiSchema.fields || {};
      return fieldsMap[fullKey] || fieldsMap[normalizeSchemaPath(fullKey)] || {};
    }

    function lookupSectionSchema(fullKey) {
      const sectionsMap = uiSchema.sections || {};
      return sectionsMap[fullKey] || sectionsMap[normalizeSchemaPath(fullKey)] || {};
    }

    function resolveFieldText(key, fullKey, comment) {
      const parsed = splitComment(comment);
      const schema = lookupFieldSchema(fullKey);
      const title = parsed.title || schema.label || '';
      const extra = parsed.extra || schema.description || '';
      return {
        title,
        extra,
        choices: Array.isArray(schema.choices) ? schema.choices : null,
        suggestions: Array.isArray(schema.suggestions) ? schema.suggestions : null,
        displayKey: key,
      };
    }

    function resolveSectionText(key, fullKey, comment) {
      const parsed = splitComment(comment);
      const schema = lookupSectionSchema(fullKey);
      return {
        title: parsed.title || schema.label || '',
        extra: parsed.extra || schema.description || '',
      };
    }

    function ensureSuggestionList(fullKey, suggestions) {
      const safeId = `${uid}-sug-${fullKey.replace(/[^A-Za-z0-9_-]/g, '_')}`;
      let dl = document.getElementById(safeId);
      if (!dl) {
        dl = el('datalist');
        dl.id = safeId;
        for (const item of suggestions) {
          const opt = el('option');
          opt.value = item;
          dl.append(opt);
        }
        datalistsWrap.append(dl);
      }
      return safeId;
    }

    function syncControls() {
      fileSelect.disabled = busy || !fileSelect.options.length;
      reloadBtn.disabled = busy || !fileSelect.options.length;
      saveBtn.disabled = busy || !revision || !changes.size;
      saveBtn.textContent = changes.size ? `保存配置 (${changes.size})` : '保存配置';
      featuredCard.inert = busy;
      advancedBody.inert = busy;

      let nonFeaturedDirty = 0;
      for (const id of changes.keys()) {
        if (!featuredIds.has(id)) nonFeaturedDirty += 1;
      }
      if (nonFeaturedDirty > 0) {
        advDirtyPill.textContent = `高级区含 ${nonFeaturedDirty} 处未保存修改`;
        advDirtyPill.hidden = false;
      } else {
        advDirtyPill.hidden = true;
      }
    }

    function commitChange(fieldId, nextKind, nextValue, sourceBinding) {
      const orig = originalsById.get(fieldId);
      const isDirty = !(orig && nextKind === orig.kind && nextValue === orig.value);
      if (isDirty) changes.set(fieldId, { kind: nextKind, value: nextValue });
      else changes.delete(fieldId);

      const list = bindingsById.get(fieldId);
      if (list) {
        for (const binding of list) {
          binding.sync(nextKind, nextValue, isDirty, binding === sourceBinding);
        }
      }
      syncControls();
    }

    function registerBinding(fieldId, binding) {
      if (!bindingsById.has(fieldId)) bindingsById.set(fieldId, new Set());
      bindingsById.get(fieldId).add(binding);
    }

    function createScalarRow(key, field, fullKey, comment, scopeTag) {
      const meta = resolveFieldText(key, fullKey, comment);
      const isIndexKey = /^\[\d+\]$/.test(key);
      const fallbackLabel = isIndexKey ? `第 ${Number(key.slice(1, -1)) + 1} 项` : key;
      const headingText = meta.title || fallbackLabel;

      const row = el('div', undefined, 'cfg-row');
      row.dataset.pathKey = fullKey;
      row.dataset.searchText = [headingText, meta.extra, fullKey, comment || ''].join(' ').toLowerCase();

      const labelCol = el('div', undefined, 'cfg-label-col');
      const controlId = `${uid}-${scopeTag}-field-${field.id}`;
      const label = el('label', headingText);
      label.htmlFor = controlId;
      label.title = [fullKey, meta.title, meta.extra].filter(Boolean).join('\n');
      if (!meta.title && !isIndexKey) label.classList.add('raw-key');
      labelCol.append(label);

      if (meta.extra) {
        labelCol.append(el('p', meta.extra, 'cfg-comment-extra'));
      }
      if (meta.title) {
        labelCol.append(el('span', scopeTag === 'feat' ? fullKey : key, 'cfg-key-pill'));
      }

      const controlsCol = el('div', undefined, 'cfg-controls-col');
      const ctrlMeta = el('div', undefined, 'cfg-ctrl-meta');
      const ctrlMetaLeft = el('div', undefined, 'cfg-ctrl-meta-left');
      const typeLabelText = meta.choices
        ? '下拉选项'
        : field.options === 'model'
          ? '模型路径'
          : field.options === 'path'
            ? '文件路径'
            : TYPE_LABELS[field.kind] || field.kind;
      const typeTag = el('span', typeLabelText, 'cfg-type-tag');
      const dirtyBadge = el('span', '已修改', 'cfg-dirty-badge');
      dirtyBadge.hidden = true;
      ctrlMetaLeft.append(typeTag, dirtyBadge);

      const resetBtn = el('button', '撤销', 'cfg-reset-btn');
      resetBtn.type = 'button';
      resetBtn.hidden = true;
      ctrlMeta.append(ctrlMetaLeft, resetBtn);

      const inputSlot = el('div', undefined, 'cfg-input-slot');
      controlsCol.append(ctrlMeta, inputSlot);
      row.append(labelCol, controlsCol);

      const orig = originalsById.get(field.id) || { kind: field.kind, value: field.value };
      originalsById.set(field.id, orig);

      let currentKind = orig.kind;
      let currentValue = orig.value;
      let typeSel = null;
      let inputControl = null;
      let boolLabelWrap = null;
      let boolStateSpan = null;
      let modelPicker = null;

      const binding = {
        sync(nextKind, nextValue, isDirty, isSource) {
          row.classList.toggle('dirty', isDirty);
          dirtyBadge.hidden = !isDirty;
          resetBtn.hidden = !isDirty;
          if (isSource) {
            currentKind = nextKind;
            currentValue = nextValue;
            if (boolLabelWrap && boolStateSpan) {
              boolLabelWrap.classList.toggle('is-on', Boolean(nextValue));
              boolStateSpan.textContent = nextValue ? '已开启' : '已关闭';
            }
            return;
          }
          const kindChanged = nextKind !== currentKind;
          currentKind = nextKind;
          currentValue = nextValue;
          if (typeSel && typeSel.value !== nextKind) typeSel.value = nextKind;
          if (kindChanged) {
            mountControl();
            return;
          }
          applyValueToControl();
        },
      };

      function applyValueToControl() {
        if (!inputControl) return;
        if (currentKind === 'bool') {
          inputControl.checked = Boolean(currentValue);
          if (boolLabelWrap && boolStateSpan) {
            boolLabelWrap.classList.toggle('is-on', Boolean(currentValue));
            boolStateSpan.textContent = currentValue ? '已开启' : '已关闭';
          }
        } else if (currentKind === 'null') {
          inputControl.value = '空值 (null)';
        } else {
          const strVal = currentValue === null || currentValue === undefined ? '' : String(currentValue);
          if (inputControl.tagName === 'SELECT') {
            ensureChoiceOption(inputControl, strVal);
          }
          if (inputControl.value !== strVal) inputControl.value = strVal;
        }
      }

      function ensureChoiceOption(selectNode, val) {
        if (![...selectNode.options].some((o) => o.value === val)) {
          const customOpt = el('option', `当前值（${val}）`);
          customOpt.value = val;
          selectNode.append(customOpt);
        }
      }

      function onUserEdit() {
        const nextValue = currentKind === 'null'
          ? null
          : currentKind === 'bool'
            ? inputControl.checked
            : inputControl.value;
        commitChange(field.id, currentKind, nextValue, binding);
      }

      function mountControl() {
        inputSlot.replaceChildren();
        inputControl = null;
        boolLabelWrap = null;
        boolStateSpan = null;
        modelPicker = null;

        let holder = inputSlot;
        if (orig.kind === 'null') {
          const nullWrap = el('div', undefined, 'cfg-null-wrap');
          if (!typeSel) {
            typeSel = el('select');
            typeSel.setAttribute('aria-label', `${headingText}的值类型`);
            for (const [val, labelName] of Object.entries(TYPE_LABELS)) {
              const opt = el('option', labelName);
              opt.value = val;
              typeSel.append(opt);
            }
            typeSel.addEventListener('change', () => {
              currentKind = typeSel.value;
              currentValue = currentKind === 'null'
                ? null
                : currentKind === 'bool'
                  ? false
                  : orig.kind === currentKind
                    ? orig.value
                    : '';
              mountControl();
              commitChange(field.id, currentKind, currentValue, binding);
            });
          }
          typeSel.value = currentKind;
          const inner = el('div');
          nullWrap.append(typeSel, inner);
          inputSlot.append(nullWrap);
          holder = inner;
        }

        if (currentKind === 'bool') {
          boolLabelWrap = el('label', undefined, 'cfg-bool-toggle');
          inputControl = el('input');
          inputControl.type = 'checkbox';
          inputControl.id = controlId;
          inputControl.checked = Boolean(currentValue);
          boolStateSpan = el('span', currentValue ? '已开启' : '已关闭', 'cfg-bool-state');
          boolLabelWrap.classList.toggle('is-on', Boolean(currentValue));
          inputControl.addEventListener('change', onUserEdit);
          boolLabelWrap.append(inputControl, boolStateSpan);
          holder.append(boolLabelWrap);
          return;
        }

        if (currentKind === 'null') {
          inputControl = el('input');
          inputControl.id = controlId;
          inputControl.value = '空值 (null)';
          inputControl.readOnly = true;
          holder.append(inputControl);
          return;
        }

        if (currentKind === 'text' && meta.choices && meta.choices.length) {
          inputControl = el('select');
          inputControl.id = controlId;
          for (const item of meta.choices) {
            const opt = el('option', item.label || item.value);
            opt.value = item.value;
            inputControl.append(opt);
          }
          const strVal = currentValue === null || currentValue === undefined ? '' : String(currentValue);
          ensureChoiceOption(inputControl, strVal);
          inputControl.value = strVal;
          inputControl.addEventListener('change', onUserEdit);
          holder.append(inputControl);
          return;
        }

        const useTextarea = currentKind === 'text'
          && !field.options
          && !(meta.suggestions && meta.suggestions.length)
          && (String(currentValue || '').includes('\n') || String(currentValue || '').length > 90);
        inputControl = el(useTextarea ? 'textarea' : 'input');
        inputControl.id = controlId;
        inputControl.value = currentValue === null || currentValue === undefined ? '' : String(currentValue);
        if (currentKind === 'int' || currentKind === 'float') {
          inputControl.type = 'number';
          inputControl.step = currentKind === 'int' ? '1' : 'any';
          inputControl.required = true;
        } else if (meta.suggestions && meta.suggestions.length) {
          inputControl.setAttribute('list', ensureSuggestionList(fullKey, meta.suggestions));
        } else if (field.options === 'path') {
          inputControl.setAttribute('list', `${uid}-path-options`);
        } else if (useTextarea) {
          inputControl.rows = String(currentValue || '').includes('\n') ? 3 : 2;
        }
        inputControl.addEventListener('input', onUserEdit);
        holder.append(inputControl);

        if (currentKind === 'text' && field.options === 'model' && modelOptions.length) {
          modelPicker = el('select');
          modelPicker.setAttribute('aria-label', `快捷选择 ${headingText}`);
          modelPicker.append(el('option', '从已有模型路径快捷填入…'));
          for (const model of modelOptions) {
            const opt = el('option', model);
            opt.value = model;
            modelPicker.append(opt);
          }
          modelPicker.addEventListener('change', () => {
            if (modelPicker.selectedIndex === 0) return;
            inputControl.value = modelPicker.value;
            modelPicker.selectedIndex = 0;
            onUserEdit();
          });
          holder.append(modelPicker);
        }
      }

      resetBtn.addEventListener('click', () => {
        commitChange(field.id, orig.kind, orig.value, null);
      });

      mountControl();
      registerBinding(field.id, binding);
      return row;
    }

    function indexScalars(node, pathPrefix, outMap) {
      if (!node) return;
      if (node.kind === 'map') {
        for (const child of node.children) {
          const fullKey = pathPrefix ? `${pathPrefix}.${child.key}` : child.key;
          if (child.node.kind === 'map' || child.node.kind === 'list') {
            indexScalars(child.node, fullKey, outMap);
          } else {
            outMap.set(fullKey, {
              key: child.key,
              fullKey,
              field: child.node,
              comment: child.comment || null,
            });
          }
        }
      } else if (node.kind === 'list') {
        node.children.forEach((child, idx) => {
          const key = `[${idx}]`;
          const fullKey = pathPrefix ? `${pathPrefix}.${key}` : key;
          if (child.kind === 'map' || child.kind === 'list') {
            indexScalars(child, fullKey, outMap);
          } else {
            outMap.set(fullKey, { key, fullKey, field: child, comment: null });
          }
        });
      }
    }

    function renderTreeNode(key, field, depth = 0, pathPrefix = '', comment = null) {
      const fullKey = pathPrefix ? `${pathPrefix}.${key}` : key;
      const isIndexKey = /^\[\d+\]$/.test(key);

      if (field.kind === 'map' || field.kind === 'list') {
        const secMeta = resolveSectionText(key, fullKey, comment);
        const group = el('details');
        group.open = false;
        group.dataset.sectionKey = fullKey;
        const fallbackTitle = isIndexKey ? `第 ${Number(key.slice(1, -1)) + 1} 项` : key;
        const displayTitle = secMeta.title || fallbackTitle;
        group.dataset.searchText = [displayTitle, secMeta.extra, fullKey, comment || ''].join(' ').toLowerCase();

        const summary = el('summary', undefined, 'cfg-section-summary');
        const sumLeft = el('div', undefined, 'cfg-summary-left');
        sumLeft.append(el('span', '▸', 'cfg-section-caret'));
        const sumMain = el('div', undefined, 'cfg-summary-main');
        const sumTop = el('div', undefined, 'cfg-summary-top');
        sumTop.append(el('span', displayTitle, 'cfg-summary-title'));
        if (secMeta.title && !isIndexKey) {
          sumTop.append(el('span', key, 'cfg-summary-key'));
        }
        sumMain.append(sumTop);
        if (secMeta.extra) {
          sumMain.append(el('div', secMeta.extra, 'cfg-summary-desc'));
        }
        sumLeft.append(sumMain);
        const kindWord = field.kind === 'map' ? '项' : '个元素';
        const scalarTotal = countScalars(field);
        const countText = field.kind === 'map' && scalarTotal > field.children.length
          ? `${field.children.length} 组 · ${scalarTotal} 项`
          : `${field.children.length} ${kindWord}`;
        summary.append(sumLeft, el('span', countText, 'cfg-summary-meta'));
        group.title = [fullKey, secMeta.title, secMeta.extra].filter(Boolean).join('\n');

        const content = el('div', undefined, 'cfg-group');
        field.children.forEach((child, index) => {
          content.append(
            field.kind === 'map'
              ? renderTreeNode(child.key, child.node, depth + 1, fullKey, child.comment || null)
              : renderTreeNode(`[${index}]`, child, depth + 1, fullKey, null)
          );
        });
        group.append(summary, content);
        return group;
      }

      return createScalarRow(key, field, fullKey, comment, 'adv');
    }

    function renderFeaturedSection(scalarMap) {
      featuredCard.replaceChildren();
      featuredIds.clear();

      const groups = uiSchema.featured_groups || [];
      const items = uiSchema.featured_fields || [];
      const groupedRows = new Map();
      let totalFeatured = 0;

      for (const item of items) {
        const entry = scalarMap.get(item.path);
        if (!entry) continue;
        featuredIds.add(entry.field.id);
        totalFeatured += 1;
        const gid = item.group || 'default';
        if (!groupedRows.has(gid)) groupedRows.set(gid, []);
        groupedRows.get(gid).push(entry);
      }

      if (!totalFeatured) {
        featuredCard.hidden = true;
        return 0;
      }
      featuredCard.hidden = false;

      const hd = el('div', undefined, 'cfg-featured-hd');
      const hdLeft = el('div');
      hdLeft.append(
        el('h2', '常用关键配置'),
        el('p', '换场次和调整解说/出片效果最常改的核心项；其余详细参数已收在下方「高级配置」中按需展开。', 'cfg-featured-sub')
      );
      hd.append(hdLeft, el('span', `${totalFeatured} 项高频配置`, 'cfg-pill accent'));
      featuredCard.append(hd);

      const groupMetaById = new Map(groups.map((g) => [g.id, g]));
      for (const [gid, entries] of groupedRows.entries()) {
        const gMeta = groupMetaById.get(gid) || { title: '核心配置', description: '' };
        const block = el('div', undefined, 'cfg-featured-group');
        block.dataset.featuredGroup = gid;
        const gHd = el('div', undefined, 'cfg-featured-group-hd');
        gHd.append(el('h3', gMeta.title));
        if (gMeta.description) gHd.append(el('span', gMeta.description, 'cfg-featured-group-desc'));
        block.append(gHd);

        for (const entry of entries) {
          block.append(createScalarRow(entry.key, entry.field, entry.fullKey, entry.comment, 'feat'));
        }
        featuredCard.append(block);
      }
      return totalFeatured;
    }

    function filterAdvancedNode(node, kw) {
      if (node.classList.contains('cfg-row')) {
        const match = (node.dataset.searchText || '').includes(kw);
        node.hidden = !match;
        return match ? 1 : 0;
      }
      if (node.tagName === 'DETAILS') {
        const groupDiv = node.querySelector(':scope > .cfg-group');
        const selfMatch = (node.dataset.searchText || '').includes(kw);
        let matchedCount = 0;
        if (groupDiv) {
          for (const child of groupDiv.children) {
            matchedCount += filterAdvancedNode(child, kw);
          }
        }
        if (selfMatch && matchedCount === 0 && groupDiv) {
          groupDiv.querySelectorAll('.cfg-row, details').forEach((n) => { n.hidden = false; });
          matchedCount = Math.max(1, groupDiv.querySelectorAll('.cfg-row').length);
        }
        node.hidden = matchedCount === 0;
        if (matchedCount > 0) node.open = true;
        return matchedCount;
      }
      return 0;
    }

    function applyFilter() {
      const kw = activeFilter.trim().toLowerCase();
      if (!kw) {
        if (preFilterState) {
          advancedShell.open = preFilterState.advOpen;
          const allDetails = [...fieldsWrap.querySelectorAll('details')];
          allDetails.forEach((d, idx) => {
            d.open = idx < preFilterState.detailStates.length ? preFilterState.detailStates[idx] : false;
          });
          preFilterState = null;
        }
        emptySearchBox.hidden = true;
        featuredCard.hidden = !featuredIds.size;
        featuredCard.querySelectorAll('.cfg-featured-group, .cfg-row').forEach((n) => { n.hidden = false; });
        advancedShell.hidden = false;
        fieldsWrap.querySelectorAll('.cfg-row, details').forEach((n) => { n.hidden = false; });
        return;
      }

      if (!preFilterState) {
        preFilterState = {
          advOpen: advancedShell.open,
          detailStates: [...fieldsWrap.querySelectorAll('details')].map((d) => d.open),
        };
      }

      let featHits = 0;
      for (const group of featuredCard.querySelectorAll('.cfg-featured-group')) {
        let groupHits = 0;
        for (const row of group.querySelectorAll('.cfg-row')) {
          const ok = (row.dataset.searchText || '').includes(kw);
          row.hidden = !ok;
          if (ok) groupHits += 1;
        }
        group.hidden = groupHits === 0;
        featHits += groupHits;
      }
      featuredCard.hidden = featHits === 0;

      let advHits = 0;
      for (const child of fieldsWrap.children) {
        advHits += filterAdvancedNode(child, kw);
      }
      advancedShell.hidden = advHits === 0;
      if (advHits > 0) advancedShell.open = true;

      if (featHits === 0 && advHits === 0) {
        emptySearchBox.textContent = `没有找到与「${activeFilter.trim()}」匹配的配置项。`;
        emptySearchBox.hidden = false;
      } else {
        emptySearchBox.hidden = true;
      }
    }

    function populate(name, snapshot) {
      uiSchema = snapshot.ui || { config_labels: {}, featured_groups: [], featured_fields: [], sections: {}, fields: {} };
      modelOptions = snapshot.options.model || [];
      for (const [kind, values] of Object.entries(snapshot.options)) {
        const dl = kind === 'path' ? pathDatalist : modelDatalist;
        dl.replaceChildren(...values.map((v) => {
          const opt = el('option');
          opt.value = v;
          return opt;
        }));
      }

      const preserveOpen = name === loaded;
      const prevAdvOpen = preserveOpen ? advancedShell.open : false;
      const prevOpenGroups = preserveOpen
        ? [...fieldsWrap.querySelectorAll('details')].map((group) => group.open)
        : [];

      originalsById.clear();
      bindingsById.clear();
      changes.clear();
      preFilterState = null;

      const scalarMap = new Map();
      indexScalars(snapshot.fields, '', scalarMap);

      const featuredCount = renderFeaturedSection(scalarMap);

      fieldsWrap.replaceChildren(
        ...snapshot.fields.children.map(({ key, comment, node }) => renderTreeNode(key, node, 0, '', comment || null))
      );

      const totalScalars = countScalars(snapshot.fields);
      const topGroupCount = snapshot.fields.children.filter(
        ({ node }) => node.kind === 'map' || node.kind === 'list'
      ).length;
      advCountPill.textContent = `${topGroupCount} 个分组 · 共 ${totalScalars} 项`;
      if (!featuredCount) {
        advancedShell.open = true;
      } else {
        advancedShell.open = prevAdvOpen;
      }

      fieldsWrap.querySelectorAll('details').forEach((group, index) => {
        group.open = index < prevOpenGroups.length ? prevOpenGroups[index] : false;
      });

      toc.replaceChildren();
      toc.hidden = snapshot.fields.children.length <= 1;
      for (const { key, comment, node } of snapshot.fields.children) {
        const secMeta = node.kind === 'map' || node.kind === 'list'
          ? resolveSectionText(key, key, comment)
          : resolveFieldText(key, key, comment);
        const btn = el('button');
        btn.type = 'button';
        if (secMeta.title) {
          const shortTitle = secMeta.title.length > 14 ? `${secMeta.title.slice(0, 14)}…` : secMeta.title;
          btn.append(el('span', shortTitle));
          if (!compact) btn.append(el('span', key, 'cfg-toc-sub'));
          btn.title = [key, secMeta.title, secMeta.extra].filter(Boolean).join('\n');
        } else {
          btn.textContent = key;
        }
        btn.addEventListener('click', () => {
          const target = [...fieldsWrap.children].find(
            (g) => g.dataset.sectionKey === key || g.dataset.pathKey === key
          );
          if (!target) return;
          advancedShell.open = true;
          if (target.tagName === 'DETAILS') target.open = true;
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          for (const b of toc.children) b.classList.toggle('active', b === btn);
        });
        toc.append(btn);
      }
      if (toc.firstElementChild) toc.firstElementChild.classList.add('active');

      loaded = name;
      revision = snapshot.revision;
      applyFilter();
      syncControls();
    }

    async function sync(name, body) {
      busy = true;
      syncControls();
      report(body ? '正在保存配置…' : '正在载入配置…');
      try {
        const snapshot = await requestJson(`/api/configs/${encodeURIComponent(name)}`, body);
        populate(name, snapshot);
        const labelText = uiSchema.config_labels?.[name] || name;
        if (body) {
          report(snapshot.saved ? `已保存「${labelText}」并重新载入，原配置文件已更新。` : '配置值未发生变化，已重新载入。');
          if (snapshot.saved && onSaved) onSaved(name);
        } else {
          report(`已载入「${labelText}」（常用项已直接展开，其余高级参数可按需展开或搜索）。`);
        }
      } catch (error) {
        if (loaded) fileSelect.value = loaded;
        report(error.message, true);
      } finally {
        busy = false;
        syncControls();
      }
    }

    function discard() {
      return !changes.size || window.confirm('当前有未保存的配置修改，确定放弃吗？');
    }

    fileSelect.addEventListener('change', () => {
      if (discard()) sync(fileSelect.value);
      else fileSelect.value = loaded;
    });
    reloadBtn.addEventListener('click', () => {
      if (discard()) sync(fileSelect.value);
    });
    searchInput.addEventListener('input', () => {
      activeFilter = searchInput.value;
      applyFilter();
    });
    expandAllBtn.addEventListener('click', () => {
      fieldsWrap.querySelectorAll('details').forEach((d) => { d.open = true; });
    });
    collapseAllBtn.addEventListener('click', () => {
      fieldsWrap.querySelectorAll('details').forEach((d) => { d.open = false; });
    });
    form.addEventListener('invalid', (event) => {
      let cur = event.target instanceof HTMLElement ? event.target.parentElement : null;
      while (cur && cur !== form) {
        if (cur.tagName === 'DETAILS') cur.open = true;
        cur = cur.parentElement;
      }
      report('存在格式不合法或为空的必填数字字段，已自动展开定位，请修正后再保存。', true);
    }, true);
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      if (!saveBtn.disabled) {
        sync(loaded, { revision, changes: Object.fromEntries(changes) });
      }
    });

    async function start() {
      try {
        const configs = await requestJson('/api/configs');
        fileSelect.replaceChildren();
        for (const config of configs) {
          const display = config.label && config.label !== config.id
            ? `${config.label} (${config.id})`
            : config.id;
          const opt = el('option', `${display} · ${config.path}`);
          opt.value = config.id;
          fileSelect.append(opt);
        }
        if (fileSelect.options.length) {
          if (initialConfig && [...fileSelect.options].some((o) => o.value === initialConfig)) {
            fileSelect.value = initialConfig;
          }
          await sync(fileSelect.value);
        } else {
          report('尚未登记配置文件，启动控制台时可添加 --config 名称=YAML路径。');
        }
      } catch (error) {
        report(error.message, true);
      }
    }

    start();
    return {
      reloadList: start,
      selectConfig(id) {
        if (id && [...fileSelect.options].some((o) => o.value === id) && id !== loaded && discard()) {
          fileSelect.value = id;
          sync(id);
        }
      },
    };
  }

  global.mountConfigEditor = mountConfigEditor;

  document.addEventListener('DOMContentLoaded', () => {
    const pageRoot = document.getElementById('config-root');
    if (pageRoot) mountConfigEditor(pageRoot, { compact: false });
  });
})(window);
