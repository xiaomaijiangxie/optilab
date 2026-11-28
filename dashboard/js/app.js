(function () {
    "use strict";

    const $ = (sel) => document.querySelector(sel);
    const TOOL_ORDER = ["sfr", "color", "distortion", "step_chart", "white_balance", "calibrate"];
    const orderedTools = (schema) => TOOL_ORDER.filter(id => schema[id]).map(id => [id, schema[id]]);

    /* ═══════════════════════════════════════════════════════════════════════
       开场动画
       ═══════════════════════════════════════════════════════════════════════ */
    const splash = $("#splash");
    const mainApp = $("#main-app");

    setTimeout(() => {
        splash.classList.add("fade-out");
        mainApp.style.opacity = "1";
        setTimeout(() => splash.remove(), 700);
    }, 2400);

    /* ═══════════════════════════════════════════════════════════════════════
       DOM 引用
       ═══════════════════════════════════════════════════════════════════════ */
    const els = {
        uploadSection:   $("#upload-section"),
        progressSection: $("#progress-section"),
        resultsSection:  $("#results-section"),
        dropZone:        $("#drop-zone"),
        fileInput:       $("#file-input"),
        pickFileBtn:     $("#pick-file-btn"),
        pickFolderBtn:   $("#pick-folder-btn"),
        imagePreview:    $("#image-preview"),
        promptInput:     $("#prompt-input"),
        analyzeBtn:      $("#analyze-btn"),
        offlineCb:       $("#offline-checkbox"),
        progressFilename:$("#progress-filename"),
        progressSteps:   $("#progress-steps"),
        reuploadBtn:     $("#reupload-btn"),
        resultsFilename: $("#results-filename"),
        resultsPrompt:   $("#results-prompt"),
        resetBtn:        $("#reset-btn"),
        modulesContainer:$("#modules-container"),
        errorsContainer: $("#errors-container"),
        reportSection:   $("#report-section"),
        reportContent:   $("#report-content"),
        chatSection:     $("#chat-section"),
        chatMessages:    $("#chat-messages"),
        chatInput:       $("#chat-input"),
        chatSendBtn:     $("#chat-send-btn"),
        toastContainer:  $("#toast-container"),
        suggestedPrompts:document.querySelectorAll(".suggested-prompt"),
        paramsPanel:     $("#params-panel"),
        paramsFields:    $("#params-fields"),
        paramsShowBtn:   $("#params-show-btn"),
        paramsToggleBtn: $("#params-toggle-btn"),
        exportBtn:       $("#export-btn"),
    };

    let uploadedFiles = [];
    let lastResult = null;
    let paramsSchema = null;
    let activeAdvancedTool = null;
    let advancedSnapshot = null;

    /* ═══════════════════════════════════════════════════════════════════════
       Toast 通知
       ═══════════════════════════════════════════════════════════════════════ */
    function toast(message, type) {
        type = type || "info";
        const el = document.createElement("div");
        el.className = `toast ${type}`;
        el.textContent = message;
        els.toastContainer.appendChild(el);
        setTimeout(() => {
            el.classList.add("removing");
            setTimeout(() => el.remove(), 300);
        }, 3000);
    }

    function inputTypeForParam(meta) {
        const type = String(meta.type || "").toLowerCase();
        if (type.includes("bool")) return "checkbox";
        if (type.includes("int") || type.includes("float")) return "number";
        return "text";
    }

    function valueToInput(value) {
        if (Array.isArray(value)) return value.join(",");
        if (value === null || value === undefined) return "";
        return String(value);
    }

    function parseParamValue(input, meta) {
        const type = String(meta.type || "").toLowerCase();
        if (type.includes("bool")) return input.checked;
        if (type.includes("int")) return parseInt(input.value, 10);
        if (type.includes("float")) return parseFloat(input.value);
        if (type.includes("tuple") || type.includes("list")) {
            return input.value
                .split(",")
                .map((item) => item.trim())
                .filter(Boolean)
                .map((item) => {
                    const num = Number(item);
                    return Number.isFinite(num) ? num : item;
                });
        }
        return input.value;
    }

    function renderParamsPanel(schema) {
        if (!els.paramsFields || !schema) return;
        els.paramsFields.innerHTML = "";
        for (const [toolId, toolInfo] of orderedTools(schema)) {
            const params = toolInfo.params || {};
            if (!Object.keys(params).length) continue;

            const group = document.createElement("div");
            group.className = "param-group";
            group.dataset.tool = toolId;

            const headerRow = document.createElement("div");
            headerRow.className = "param-group-header";
            const title = document.createElement("span");
            title.className = "param-group-title";
            title.textContent = toolInfo.name || toolId;
            headerRow.appendChild(title);
            const resetBtn = document.createElement("button");
            resetBtn.className = "param-reset-btn";
            resetBtn.textContent = "恢复默认";
            resetBtn.type = "button";
            resetBtn.addEventListener("click", () => resetGroupDefaults(group, toolId, params));
            headerRow.appendChild(resetBtn);
            group.appendChild(headerRow);

            for (const [paramName, meta] of Object.entries(params)) {
                const type = String(meta.type || "").toLowerCase();
                const row = document.createElement("div");
                row.className = "param-row";

                const labelWrap = document.createElement("div");
                labelWrap.className = "param-label-wrap";
                const nameEl = document.createElement("span");
                nameEl.className = "param-label";
                nameEl.textContent = meta.desc || paramName;
                labelWrap.appendChild(nameEl);
                row.appendChild(labelWrap);

                const controlWrap = document.createElement("div");
                controlWrap.className = "param-control";

                if (type.includes("tuple[int,int,int,int]")) {
                    // ROI: 4 个分别标注的输入框
                    const labels = ["X", "Y", "宽", "高"];
                    const container = document.createElement("div");
                    container.className = "param-roi-group";
                    for (let i = 0; i < 4; i++) {
                        const cell = document.createElement("div");
                        cell.className = "param-roi-cell";
                        const lbl = document.createElement("span");
                        lbl.className = "param-roi-label";
                        lbl.textContent = labels[i];
                        cell.appendChild(lbl);
                        const inp = document.createElement("input");
                        inp.type = "number"; inp.step = "1";
                        inp.className = "param-input param-roi-input";
                        inp.dataset.tool = toolId;
                        inp.dataset.param = paramName;
                        inp.dataset.paramType = meta.type;
                        inp.dataset.roiIndex = String(i);
                        inp.placeholder = "自动";
                        inp.addEventListener("input", () => markModified(row));
                        cell.appendChild(inp);
                        container.appendChild(cell);
                    }
                    controlWrap.appendChild(container);
                    const hint = document.createElement("div");
                    hint.className = "param-hint";
                    hint.textContent = "留空则自动检测，填写则手动指定区域 (像素)";
                    controlWrap.appendChild(hint);

                } else if (type.includes("tuple[int,int]")) {
                    // board_size: 两个并排输入
                    const labels = ["列", "行"];
                    const defVals = Array.isArray(meta.default) ? meta.default : [9, 6];
                    const container = document.createElement("div");
                    container.className = "param-tuple-group";
                    for (let i = 0; i < 2; i++) {
                        const cell = document.createElement("div");
                        cell.className = "param-roi-cell";
                        const lbl = document.createElement("span");
                        lbl.className = "param-roi-label";
                        lbl.textContent = labels[i];
                        cell.appendChild(lbl);
                        const inp = document.createElement("input");
                        inp.type = "number"; inp.step = "1"; inp.min = "1";
                        inp.className = "param-input param-tuple-input";
                        inp.value = defVals[i];
                        inp.dataset.tool = toolId;
                        inp.dataset.param = paramName;
                        inp.dataset.paramType = meta.type;
                        inp.dataset.roiIndex = String(i);
                        inp.addEventListener("input", () => markModified(row));
                        cell.appendChild(inp);
                        container.appendChild(cell);
                    }
                    controlWrap.appendChild(container);

                } else if (type.includes("list[tuple]") || type.includes("list")) {
                    // 多 ROI: 用可视化的多行输入代替裸 JSON
                    const container = document.createElement("div");
                    container.className = "param-multi-roi";
                    container.dataset.tool = toolId;
                    container.dataset.param = paramName;
                    container.dataset.paramType = meta.type;

                    const addBtn = document.createElement("button");
                    addBtn.type = "button";
                    addBtn.className = "param-add-roi-btn";
                    addBtn.textContent = "+ 添加 ROI 区域";
                    addBtn.addEventListener("click", () => {
                        addRoiRow(container);
                        markModified(row);
                    });

                    const roiList = document.createElement("div");
                    roiList.className = "param-roi-list";
                    container.appendChild(roiList);
                    container.appendChild(addBtn);
                    controlWrap.appendChild(container);

                    const hint = document.createElement("div");
                    hint.className = "param-hint";
                    hint.textContent = "不添加则自动检测；每行一个矩形区域 (左上角 x,y 到右下角 x,y)";
                    controlWrap.appendChild(hint);

                } else if (type.includes("bool")) {
                    const toggle = document.createElement("label");
                    toggle.className = "param-toggle";
                    const inp = document.createElement("input");
                    inp.type = "checkbox";
                    inp.className = "param-input-check";
                    inp.checked = Boolean(meta.default);
                    inp.dataset.tool = toolId;
                    inp.dataset.param = paramName;
                    inp.dataset.paramType = meta.type;
                    inp.addEventListener("change", () => markModified(row));
                    const slider = document.createElement("span");
                    slider.className = "param-toggle-slider";
                    const label = document.createElement("span");
                    label.className = "param-toggle-label";
                    label.textContent = meta.default ? "开启" : "关闭";
                    inp.addEventListener("change", () => { label.textContent = inp.checked ? "开启" : "关闭"; });
                    toggle.append(inp, slider, label);
                    controlWrap.appendChild(toggle);

                } else {
                    // number / float / int
                    const inp = document.createElement("input");
                    inp.type = "number";
                    inp.className = "param-input";
                    inp.dataset.tool = toolId;
                    inp.dataset.param = paramName;
                    inp.dataset.paramType = meta.type || "";
                    inp.value = valueToInput(meta.default);
                    inp.step = type.includes("int") ? "1" : "0.01";
                    inp.addEventListener("input", () => markModified(row));
                    controlWrap.appendChild(inp);

                    if (meta.default !== null && meta.default !== undefined) {
                        const defHint = document.createElement("span");
                        defHint.className = "param-default-hint";
                        defHint.textContent = `默认: ${meta.default}`;
                        controlWrap.appendChild(defHint);
                    }
                }

                row.appendChild(controlWrap);
                group.appendChild(row);
            }
            els.paramsFields.appendChild(group);
        }
        syncParamGroups();
    }

    function addRoiRow(container) {
        const list = container.querySelector(".param-roi-list");
        const idx = list.children.length;
        const row = document.createElement("div");
        row.className = "param-roi-entry";

        const labels = ["x1", "y1", "x2", "y2"];
        for (let i = 0; i < 4; i++) {
            const cell = document.createElement("div");
            cell.className = "param-roi-cell";
            const lbl = document.createElement("span");
            lbl.className = "param-roi-label";
            lbl.textContent = labels[i];
            cell.appendChild(lbl);
            const inp = document.createElement("input");
            inp.type = "number"; inp.step = "1";
            inp.className = "param-input param-roi-input";
            inp.placeholder = "0";
            cell.appendChild(inp);
            row.appendChild(cell);
        }

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "param-roi-del";
        delBtn.innerHTML = "&times;";
        delBtn.title = "删除此 ROI";
        delBtn.addEventListener("click", () => row.remove());
        row.appendChild(delBtn);

        list.appendChild(row);
    }

    function markModified(row) {
        row.classList.add("param-modified");
    }

    function resetGroupDefaults(group, toolId, params) {
        for (const [paramName, meta] of Object.entries(params)) {
            const type = String(meta.type || "").toLowerCase();
            if (type.includes("tuple[int,int,int,int]")) {
                group.querySelectorAll(`[data-param="${paramName}"][data-roi-index]`).forEach(inp => { inp.value = ""; });
            } else if (type.includes("tuple[int,int]")) {
                const defVals = Array.isArray(meta.default) ? meta.default : [9, 6];
                group.querySelectorAll(`[data-param="${paramName}"][data-roi-index]`).forEach((inp, i) => { inp.value = defVals[i]; });
            } else if (type.includes("list")) {
                const container = group.querySelector(`[data-param="${paramName}"].param-multi-roi`);
                if (container) container.querySelector(".param-roi-list").innerHTML = "";
            } else if (type.includes("bool")) {
                const inp = group.querySelector(`[data-param="${paramName}"]`);
                if (inp) inp.checked = Boolean(meta.default);
            } else {
                const inp = group.querySelector(`[data-param="${paramName}"]`);
                if (inp) inp.value = valueToInput(meta.default);
            }
        }
        group.querySelectorAll(".param-modified").forEach(el => el.classList.remove("param-modified"));
        toast("已恢复默认参数", "info");
    }

    async function ensureParamsSchema() {
        if (paramsSchema) return paramsSchema;
        paramsSchema = await api.paramsSchema();
        renderParamsPanel(paramsSchema);
        return paramsSchema;
    }

    function collectModuleParams() {
        const params = {};
        if (!els.paramsFields) return params;

        // Standard inputs (number, checkbox)
        const inputs = els.paramsFields.querySelectorAll("input[data-tool][data-param]:not([data-roi-index])");
        for (const input of inputs) {
            const toolId = input.dataset.tool;
            const paramName = input.dataset.param;
            const type = String(input.dataset.paramType || "").toLowerCase();
            let value;
            if (type.includes("bool")) {
                value = input.checked;
            } else if (type.includes("int")) {
                value = parseInt(input.value, 10);
            } else if (type.includes("float")) {
                value = parseFloat(input.value);
            } else {
                value = input.value;
            }
            if (value === "" || (typeof value === "number" && isNaN(value))) continue;
            if (!params[toolId]) params[toolId] = {};
            params[toolId][paramName] = value;
        }

        // Tuple inputs (roi / board_size): grouped by [data-roi-index]
        const tupleInputs = els.paramsFields.querySelectorAll("input[data-tool][data-param][data-roi-index]");
        const tupleGroups = {};
        for (const inp of tupleInputs) {
            const key = `${inp.dataset.tool}__${inp.dataset.param}`;
            if (!tupleGroups[key]) tupleGroups[key] = { tool: inp.dataset.tool, param: inp.dataset.param, values: [] };
            tupleGroups[key].values[parseInt(inp.dataset.roiIndex)] = inp.value.trim();
        }
        for (const g of Object.values(tupleGroups)) {
            const allEmpty = g.values.every(v => v === "" || v === undefined);
            if (allEmpty) continue;
            const parsed = g.values.map(v => { const n = Number(v); return isNaN(n) ? 0 : n; });
            if (!params[g.tool]) params[g.tool] = {};
            params[g.tool][g.param] = parsed;
        }

        // Multi-ROI containers
        const multiRois = els.paramsFields.querySelectorAll(".param-multi-roi[data-tool][data-param]");
        for (const container of multiRois) {
            const toolId = container.dataset.tool;
            const paramName = container.dataset.param;
            const entries = container.querySelectorAll(".param-roi-entry");
            if (entries.length === 0) continue;
            const rois = [];
            for (const entry of entries) {
                const inputs = entry.querySelectorAll("input");
                const vals = Array.from(inputs).map(inp => parseInt(inp.value) || 0);
                if (vals.some(v => v > 0)) rois.push(vals);
            }
            if (rois.length > 0) {
                if (!params[toolId]) params[toolId] = {};
                params[toolId][paramName] = rois;
            }
        }

        return params;
    }

    function applyModuleParams(params) {
        renderParamsPanel(paramsSchema || {});
        for (const [toolId, values] of Object.entries(params || {})) {
            for (const [paramName, value] of Object.entries(values || {})) {
                const multi = els.paramsFields.querySelector(`.param-multi-roi[data-tool="${toolId}"][data-param="${paramName}"]`);
                if (multi && Array.isArray(value)) {
                    const list = multi.querySelector('.param-roi-list'); list.innerHTML = '';
                    for (const roi of value) {
                        addRoiRow(multi);
                        Array.from(list.lastElementChild.querySelectorAll('input')).forEach((input, index) => { input.value = roi[index] ?? ''; });
                    }
                    continue;
                }
                const tuple = els.paramsFields.querySelectorAll(`[data-tool="${toolId}"][data-param="${paramName}"][data-roi-index]`);
                if (tuple.length && Array.isArray(value)) {
                    tuple.forEach((input, index) => { input.value = value[index] ?? ''; });
                    continue;
                }
                const input = els.paramsFields.querySelector(`[data-tool="${toolId}"][data-param="${paramName}"]`);
                if (!input) continue;
                if (input.type === 'checkbox') input.checked = Boolean(value); else input.value = value ?? '';
            }
        }
        syncParamGroups();
    }

    /* ═══════════════════════════════════════════════════════════════════════
       文件上传
       ═══════════════════════════════════════════════════════════════════════ */
    // 点击上传区：除非点在按钮上，否则走图片选择（保持拖放区的整体可点性）
    els.dropZone.addEventListener("click", (e) => {
        if (e.target.closest("#pick-folder-btn") || e.target.closest("#pick-file-btn")) return;
        els.fileInput.click();
    });
    els.dropZone.addEventListener("dragover", (e) => { e.preventDefault(); els.dropZone.classList.add("dragover"); });
    els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
    els.dropZone.addEventListener("drop", (e) => { e.preventDefault(); els.dropZone.classList.remove("dragover"); handleFiles(e.dataTransfer.files); });
    els.fileInput.addEventListener("change", () => handleFiles(els.fileInput.files));
    els.pickFileBtn.addEventListener("click", (e) => { e.stopPropagation(); els.fileInput.click(); });
    els.pickFolderBtn.addEventListener("click", (e) => { e.stopPropagation(); pickFolder(); });

    // 走 FileSystem Access API：一次弹窗就拿到完整目录 handle，可递归读取子目录里的图片。
    // 不再依赖 <input webkitdirectory>，避免它在 Chromium 上"先弹文件框再弹目录框"的两次弹窗体验。
    async function pickFolder() {
        if (!window.showDirectoryPicker) {
            toast("当前浏览器不支持文件夹选择，请改用 Chrome / Edge", "error");
            return;
        }
        let dirHandle;
        try {
            dirHandle = await window.showDirectoryPicker({ id: "optilab-folder", mode: "read" });
        } catch (err) {
            // 用户取消选择，静默返回
            return;
        }
        const gathered = [];
        await walkHandle(dirHandle, gathered);
        if (!gathered.length) {
            toast("所选文件夹中没有找到图片", "error");
            return;
        }
        handleFiles(gathered);
    }

    async function walkHandle(dirHandle, out) {
        for await (const [name, handle] of dirHandle.entries()) {
            if (handle.kind === "file") {
                if (!/\.(jpe?g|png|bmp|tiff?|webp|gif)$/i.test(name)) continue;
                const file = await handle.getFile();
                if (file.type.startsWith("image/")) out.push(file);
            } else {
                await walkHandle(handle, out);
            }
        }
    }

    function handleFiles(fileList) {
        uploadedFiles = Array.from(fileList);
        if (!uploadedFiles.length) return;

        els.dropZone.classList.add("has-file");
        els.dropZone.querySelector(".drop-text").textContent =
            uploadedFiles.length > 1 ? `已选择 ${uploadedFiles.length} 张图片` : uploadedFiles[0].name;

        renderPreview();
        els.analyzeBtn.disabled = false;
        els.analyzeBtn.querySelector(".btn-text").textContent =
            "发送";

        toast(`已加载 ${uploadedFiles.length} 张图片`, "success");
    }

    let imageDataUrl = null;

    function renderPreview() {
        els.imagePreview.innerHTML = "";
        els.imagePreview.hidden = false;

        const files = uploadedFiles.slice(0, 3);
        for (const file of files) {
            const reader = new FileReader();
            reader.onload = function (e) {
                imageDataUrl = e.target.result;
                const wrap = document.createElement("div");
                wrap.className = "image-preview";
                wrap.innerHTML = `
                    <img class="preview-thumb" src="${e.target.result}">
                    <div class="preview-info">
                        <div class="preview-name">${escapeText(file.name)}</div>
                        <div class="preview-meta">${(file.size/1024).toFixed(0)} KB</div>
                    </div>
                `;
                // ROI button
                const roiBtn = document.createElement("button");
                roiBtn.className = "btn-small preview-roi-btn";
                roiBtn.textContent = "框选 ROI";
                roiBtn.title = "点击在图片上拖拽选择分析区域";
                roiBtn.addEventListener("click", (ev) => { ev.stopPropagation(); openRoiSelector(); });
                wrap.appendChild(roiBtn);

                if (files.length === 1) {
                    const btn = document.createElement("button");
                    btn.className = "preview-remove";
                    btn.innerHTML = "&times;";
                    btn.title = "移除";
                    btn.addEventListener("click", (ev) => { ev.stopPropagation(); clearFile(); });
                    wrap.appendChild(btn);
                }

                // Click thumbnail to open ROI selector
                wrap.querySelector(".preview-thumb").addEventListener("click", (ev) => {
                    ev.stopPropagation();
                    openRoiSelector();
                });
                wrap.querySelector(".preview-thumb").style.cursor = "pointer";
                wrap.querySelector(".preview-thumb").title = "点击框选 ROI";

                els.imagePreview.appendChild(wrap);
            };
            reader.readAsDataURL(file);
        }
        if (uploadedFiles.length > 3) {
            const more = document.createElement("div");
            more.className = "image-preview";
            more.innerHTML = `<div class="preview-info"><div class="preview-name">还有 ${uploadedFiles.length - 3} 张...</div></div>`;
            els.imagePreview.appendChild(more);
        }
    }

    function openRoiSelector() {
        if (!imageDataUrl) { toast("请先上传图片", "error"); return; }
        RoiSelector.open(imageDataUrl, function (roiList) {
            if (roiList.length === 0) return;
            applyRoisToParams(roiList);
            toast(`已选取 ${roiList.length} 个 ROI 区域`, "success");
        });
    }

    function applyRoisToParams(roiList) {
        if (!$("#advanced-dialog").open) $("#advanced-dialog").showModal();
        // Auto-show params panel
        if (els.paramsPanel.hidden) {
            ensureParamsSchema().then(() => {
                fillRoiFields(roiList);
            });
            els.paramsPanel.hidden = false;
            if (els.paramsShowBtn) els.paramsShowBtn.hidden = true;
        } else {
            fillRoiFields(roiList);
        }
    }

    function fillRoiFields(roiList) {
        if (!els.paramsFields) return;

        // Find all multi-ROI containers (list[tuple] type with "rois" param)
        const multiContainers = els.paramsFields.querySelectorAll(".param-multi-roi[data-param='rois']");
        for (const container of multiContainers) {
            const list = container.querySelector(".param-roi-list");
            list.innerHTML = "";
            for (const roi of roiList) {
                addRoiRow(container);
                const lastEntry = list.lastElementChild;
                const inputs = lastEntry.querySelectorAll("input");
                for (let i = 0; i < 4 && i < inputs.length; i++) {
                    inputs[i].value = roi[i];
                }
            }
            // Mark modified
            const row = container.closest(".param-row");
            if (row) row.classList.add("param-modified");
        }

        // Also fill single ROI fields (tuple[int,int,int,int] with "roi" param, e.g. distortion)
        const singleRoiInputs = els.paramsFields.querySelectorAll("[data-param='roi'][data-roi-index]");
        if (singleRoiInputs.length === 4 && roiList.length > 0) {
            const roi = roiList[0];
            // Convert x1,y1,x2,y2 to x,y,w,h
            const x = roi[0], y = roi[1], w = roi[2] - roi[0], h = roi[3] - roi[1];
            const vals = [x, y, w, h];
            singleRoiInputs.forEach((inp, i) => { inp.value = vals[i]; });
            const row = singleRoiInputs[0].closest(".param-row");
            if (row) row.classList.add("param-modified");
        }
    }

    function clearFile() {
        uploadedFiles = [];
        els.fileInput.value = "";
        els.imagePreview.hidden = true;
        els.imagePreview.innerHTML = "";
        els.dropZone.classList.remove("has-file");
        els.dropZone.querySelector(".drop-text").textContent = "拖拽图片到此处，或点击选择文件";
        els.analyzeBtn.disabled = false;
        els.analyzeBtn.querySelector(".btn-text").textContent = "发送";
    }

    /* ═══════════════════════════════════════════════════════════════════════
       快捷建议标签
       ═══════════════════════════════════════════════════════════════════════ */
    els.suggestedPrompts.forEach((chip) => {
        chip.addEventListener("click", () => {
            els.promptInput.value = chip.dataset.prompt;
            els.promptInput.focus();
            toast(`已填入: ${chip.textContent}`, "info");
        });
    });

    /* ═══════════════════════════════════════════════════════════════════════
       分析
       ═══════════════════════════════════════════════════════════════════════ */

    const conversation = $("#conversation");
    const dialog = $("#advanced-dialog");
    const WORKSPACE_CACHE_KEY = 'optilab.workspace.v1';
    let activeTask = null;
    let taskCard = null;
    let busy = false;
    let lastSignature = '';
    function escapeText(value) { const n = document.createElement('span'); n.textContent = String(value); return n.innerHTML; }
    function message(role, text, persist = true) {
        const box = document.createElement('div'); box.className = `work-message ${role}-message`;
        box.dataset.messageRole = role; box.dataset.messageText = text;
        const body = document.createElement('div'); body.className = 'message-body markdown-body';
        if (role === 'assistant') render.renderReport(text, body); else body.textContent = text;
        box.appendChild(body); conversation.appendChild(box); conversation.scrollTop = conversation.scrollHeight;
        if (persist) saveWorkspaceCache();
        return box;
    }
    function createTaskCard() {
        taskCard = document.createElement('div'); taskCard.className='work-message task-message';
        taskCard.innerHTML='<div class="task-status">正在提交任务…</div><details open><summary>执行记录</summary><ol class="task-events"></ol></details><div class="task-question" hidden></div><div class="task-results"></div>';
        conversation.appendChild(taskCard); lastSignature='';
        return taskCard;
    }
    function compactCacheValue(value, depth = 0) {
        if (depth > 5) return null;
        if (Array.isArray(value)) return value.slice(0, 80).map(item => compactCacheValue(item, depth + 1));
        if (value && typeof value === 'object') {
            const result = {};
            for (const [key, item] of Object.entries(value)) result[key] = compactCacheValue(item, depth + 1);
            return result;
        }
        return value;
    }
    function compactTaskForCache(task) {
        if (!task) return null;
        const keys = ['session_id','goal','status','events','plan','completed','results','errors','report_md','report_method','report_fallback_reason','question','intent','image_type','route'];
        const cached = {};
        for (const key of keys) if (task[key] !== undefined) cached[key] = compactCacheValue(task[key]);
        return cached;
    }
    function saveWorkspaceCache() {
        try {
            const items = Array.from(conversation.children).map(node => {
                if (node.classList.contains('task-message')) return {kind:'task'};
                const role = node.dataset.messageRole || (node.classList.contains('user-message') ? 'user' : 'assistant');
                return {kind:'message', role, text:node.dataset.messageText || node.textContent.trim()};
            });
            localStorage.setItem(WORKSPACE_CACHE_KEY, JSON.stringify({version:1, items, task:compactTaskForCache(activeTask)}));
        } catch (error) {
            console.warn('Workspace cache unavailable:', error);
        }
    }
    function restoreWorkspaceCache() {
        let cached;
        try { cached = JSON.parse(localStorage.getItem(WORKSPACE_CACHE_KEY) || 'null'); } catch (_) { return false; }
        if (!cached || cached.version !== 1 || !Array.isArray(cached.items)) return false;
        conversation.replaceChildren(); taskCard = null; activeTask = cached.task || null;
        for (const item of cached.items) {
            if (item.kind === 'task') createTaskCard();
            else if (item.kind === 'message' && ['user','assistant'].includes(item.role)) message(item.role, String(item.text || ''), false);
        }
        if (activeTask && !taskCard) createTaskCard();
        if (activeTask && taskCard) { lastSignature=''; drawTask(activeTask); }
        conversation.scrollTop = conversation.scrollHeight;
        return true;
    }
    function form(prompt) {
        const f = new FormData();
        f.append('prompt', prompt); f.append('module_params', JSON.stringify(collectModuleParams()));
        f.append('use_llm', String(!els.offlineCb.checked)); f.append('use_vlm', String(!els.offlineCb.checked));
        const manual = document.querySelector('[name="tool-mode"]:checked')?.value === 'manual';
        f.append('tools', manual ? Array.from(document.querySelectorAll('[data-select-tool]:checked')).map(x => x.dataset.selectTool).join(',') : '');
        uploadedFiles.forEach(x => f.append('images', x)); return f;
    }
    function setBusy(value) {
        busy = value; els.analyzeBtn.disabled = value;
        $('#stop-task-btn').hidden = !value; $('#new-task-btn').disabled = value;
        els.analyzeBtn.querySelector('.btn-text').textContent = value ? '执行中…' : '发送';
    }
    async function taskRequest(url, data) {
        const r = await fetch(url, data ? {method:'POST', body:data} : {});
        const result = await r.json(); if (!r.ok) throw new Error(result.error || `请求失败 ${r.status}`); return result;
    }
    function drawTask(t) {
        const follow = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 90;
        activeTask = t;
        const labels = {running:'正在执行', waiting_input:'需要你补充', completed:'检测计划已完成', failed:'执行遇到问题', cancelled:'已停止'};
        taskCard.querySelector('.task-status').textContent = labels[t.status] || t.status;
        const list = taskCard.querySelector('.task-events'); list.replaceChildren();
        for (const e of t.events) { const li = document.createElement('li'); li.textContent = e.text; list.appendChild(li); }
        const q = taskCard.querySelector('.task-question'); q.hidden = !t.question; q.textContent = t.question;
        const signature = JSON.stringify([t.completed, t.errors, t.report_md, t.report_method]);
        if (signature !== lastSignature) {
            lastSignature = signature; const results = taskCard.querySelector('.task-results'); results.replaceChildren();
            for (const [id, value] of Object.entries(t.results || {})) {
                if ((t.completed || []).includes(id)) results.appendChild(render.createModuleCard(id, value));
            }
            if (t.report_md) {
                const details = document.createElement('details'); details.className = 'analysis-report'; details.open = true;
                const summary = document.createElement('summary');
                summary.textContent = '分析报告';
                details.appendChild(summary);
                const source = document.createElement('div'); source.className = `report-source ${t.report_method || 'template'}`;
                source.textContent = t.report_method === 'llm' ? '模型生成 · 基于实测数据' : '基础报告 · 本地生成';
                details.appendChild(source);
                const content = document.createElement('div'); content.className = 'report-content markdown-body'; render.renderReport(t.report_md, content); details.appendChild(content); results.appendChild(details);
                const actions = document.createElement('div'); actions.className = 'report-actions';
                const download = document.createElement('button'); download.className = 'btn-small'; download.textContent = '下载报告';
                download.onclick = () => { const u = URL.createObjectURL(new Blob([t.report_md], {type:'text/markdown;charset=utf-8'})); const a = document.createElement('a'); a.href=u; a.download=`OptiLab_${t.session_id}.md`; a.click(); setTimeout(()=>URL.revokeObjectURL(u),1000); }; actions.appendChild(download);
                const exportBtn = document.createElement('a'); exportBtn.className='btn-small'; exportBtn.textContent='导出结果包'; exportBtn.href=api.exportUrl(t.session_id); results.appendChild(exportBtn);
                actions.appendChild(exportBtn); results.appendChild(actions);
            }
        }
        if (follow) conversation.scrollTop = conversation.scrollHeight;
        if (t.status !== 'running') {
            lastResult = t; setBusy(false);
            els.promptInput.placeholder = t.status === 'waiting_input' ? '补充图片、调整参数后发送“继续”…' : '询问结果，或点击“新任务”开始新的检测…';
        }
        saveWorkspaceCache();
    }
    async function poll(id) {
        try {
            const t = await taskRequest(`/api/tasks/${id}`); drawTask(t);
            if (t.status === 'running') setTimeout(() => poll(id), 900);
        } catch(e) { setBusy(false); message('assistant', `无法获取任务状态：${e.message}。点击发送可重新连接当前任务。`); }
    }
    async function startAnalysis() {
        if (busy) return;
        const text = els.promptInput.value.trim();
        if (!text && !uploadedFiles.length) return;
        if (activeTask && activeTask.status === 'running') { setBusy(true); poll(activeTask.session_id); return; }
        const attachments = uploadedFiles.length ? `\n附图：${uploadedFiles.map(x=>x.name).join('、')}` : '';
        message('user', (text || '分析当前图片') + attachments); els.promptInput.value=''; setBusy(true);
        try {
            if (activeTask && activeTask.status === 'completed' && !uploadedFiles.length) {
                const reply = await api.chat(text, {results:activeTask.results, report_md:activeTask.report_md}); message('assistant',reply.reply); setBusy(false); return;
            }
            let t;
            if (activeTask && ['waiting_input','failed','cancelled'].includes(activeTask.status)) {
                if (taskCard) {
                    conversation.appendChild(taskCard);
                    taskCard.querySelector('.task-status').textContent = '正在接收补充材料…';
                    conversation.scrollTop = conversation.scrollHeight;
                    saveWorkspaceCache();
                }
                t = await taskRequest(`/api/tasks/${activeTask.session_id}/resume`, form(text));
            } else {
                createTaskCard(); saveWorkspaceCache();
                t = await taskRequest('/api/tasks', form(text));
            }
            clearFile(); setBusy(true); drawTask(t); poll(t.session_id);
        } catch(e) { setBusy(false); message('assistant',e.message); }
    }
    els.analyzeBtn.addEventListener('click', startAnalysis);
    els.promptInput.addEventListener('keydown', e => { if (e.key==='Enter' && !e.shiftKey && !e.isComposing) {e.preventDefault(); startAnalysis();} });
    $('#stop-task-btn').onclick = async () => { if (activeTask) {try {await taskRequest(`/api/tasks/${activeTask.session_id}/cancel`,new FormData());} catch(e) {toast(e.message,'error');}} };
    $('#new-task-btn').onclick = () => {
        activeTask=null; lastResult=null; taskCard=null; lastSignature=''; clearFile();
        conversation.replaceChildren(); els.promptInput.value=''; els.promptInput.placeholder='描述你的下一个分析目标…';
        message('assistant','新的任务已准备好，请描述目标并上传材料。'); els.promptInput.focus();
    };
    function syncParamGroups() {
        document.querySelectorAll('.param-group[data-tool]').forEach(group => { group.hidden = group.dataset.tool !== activeAdvancedTool; });
        const info = paramsSchema && activeAdvancedTool ? paramsSchema[activeAdvancedTool] : null;
        const name = $('#active-tool-name'); if (name) name.textContent = info ? `${info.name}参数` : '选择上方工具查看参数';
    }
    function syncAdvancedUi() {
        const manual = document.querySelector('[name="tool-mode"]:checked')?.value === 'manual';
        const cards = Array.from(document.querySelectorAll('.tool-choice'));
        let selected = 0;
        for (const card of cards) {
            const input = card.querySelector('[data-select-tool]');
            card.classList.toggle('manual-mode', manual);
            card.classList.toggle('selected', manual ? input.checked : card.dataset.tool === activeAdvancedTool);
            if (input.checked) selected++;
        }
        $('#tool-selection-hint').textContent = manual ? '选择一个或多个工具；点击卡片可切换参数。' : '自动模式下，点击工具可查看和预设参数。';
        $('#tool-selection-count').textContent = manual ? `已选 ${selected} 项` : '自动选择';
        $('#advanced-summary').textContent = manual ? (selected ? `将手动运行 ${selected} 个工具` : '请至少选择一个工具') : '智能体自动选择工具';
        $('#advanced-apply-btn').disabled = manual && selected === 0;
        syncParamGroups();
    }
    function takeAdvancedSnapshot() {
        return {
            mode: document.querySelector('[name="tool-mode"]:checked')?.value || 'auto',
            offline: els.offlineCb.checked,
            selected: Array.from(document.querySelectorAll('[data-select-tool]:checked')).map(x => x.dataset.selectTool),
            params: collectModuleParams(),
            active: activeAdvancedTool,
        };
    }
    function restoreAdvancedSnapshot(snapshot) {
        if (!snapshot) return;
        const mode = document.querySelector(`[name="tool-mode"][value="${snapshot.mode}"]`); if (mode) mode.checked = true;
        els.offlineCb.checked = snapshot.offline;
        document.querySelectorAll('[data-select-tool]').forEach(input => { input.checked = snapshot.selected.includes(input.dataset.selectTool); });
        activeAdvancedTool = snapshot.active;
        applyModuleParams(snapshot.params);
        syncAdvancedUi();
    }
    els.paramsShowBtn.onclick = async () => {
        try {
            await ensureParamsSchema(); advancedSnapshot = takeAdvancedSnapshot();
            syncAdvancedUi(); dialog.showModal();
        } catch(e) {toast(e.message,'error');}
    };
    els.paramsToggleBtn.onclick = () => { restoreAdvancedSnapshot(advancedSnapshot); dialog.close(); };
    $('#advanced-roi-btn').onclick = () => { dialog.close(); openRoiSelector(); };
    ensureParamsSchema().then(schema => {
        for (const [id, info] of orderedTools(schema)) {
            if (!activeAdvancedTool) activeAdvancedTool = id;
            const card=document.createElement('button'); card.type='button'; card.className='tool-choice'; card.dataset.tool=id;
            const input=document.createElement('input'); input.type='checkbox'; input.dataset.selectTool=id; input.tabIndex=-1;
            const icon=document.createElement('span'); icon.className=`tool-choice-icon ${render.MODULE_META[id]?.icon || 'sfr'}`; icon.innerHTML=render.ICONS[render.MODULE_META[id]?.icon || 'sfr'];
            const copy=document.createElement('span'); copy.className='tool-choice-copy';
            const title=document.createElement('strong'); title.textContent=info.name;
            const detail=document.createElement('small'); detail.textContent=Object.keys(info.params || {}).length ? `${Object.keys(info.params).length} 个可调参数` : '无需额外参数';
            const mark=document.createElement('span'); mark.className='tool-choice-mark'; mark.textContent='✓';
            copy.append(title,detail); card.append(input,icon,copy,mark);
            card.onclick=()=>{ activeAdvancedTool=id; if(document.querySelector('[name="tool-mode"]:checked')?.value==='manual') input.checked=!input.checked; syncAdvancedUi(); };
            $('#tool-selection').appendChild(card);
        }
        syncAdvancedUi();
    }).catch(e => toast(e.message,'error'));
    document.querySelectorAll('[name="tool-mode"]').forEach(input => input.addEventListener('change', syncAdvancedUi));
    $('#advanced-cancel-btn').onclick = () => { restoreAdvancedSnapshot(advancedSnapshot); dialog.close(); };
    $('#advanced-apply-btn').onclick = () => { advancedSnapshot = takeAdvancedSnapshot(); dialog.close(); toast('高级工具设置已应用到下一次执行', 'success'); };
    // File controls remain usable while an analysis runs; submissions stay locked.
    const originalHandleFiles = handleFiles;
    handleFiles = function(files) { originalHandleFiles(files); if (busy) setBusy(true); };
    if (!restoreWorkspaceCache()) {
        const welcome = conversation.querySelector('.assistant-message');
        if (welcome) { welcome.dataset.messageRole='assistant'; welcome.dataset.messageText=welcome.textContent.trim(); }
        saveWorkspaceCache();
    } else if (activeTask?.status === 'running') {
        setBusy(true); poll(activeTask.session_id);
    }
})();

