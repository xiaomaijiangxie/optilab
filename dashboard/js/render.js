const render = {
    MODULE_META: {
        sfr:            { name: "清晰度 / MTF 分析", icon: "sfr" },
        color:          { name: "色彩准确性分析",     icon: "color" },
        distortion:     { name: "畸变分析",            icon: "distortion" },
        step_chart:     { name: "灰阶 / OECF 分析",   icon: "step_chart" },
        white_balance:  { name: "白平衡分析",          icon: "white_balance" },
        calibrate:      { name: "相机标定",            icon: "calibrate" },
    },

    METRIC_TOOLTIPS: {
        mtf50_lum:       "亮度通道 50% 对比度空间频率",
        mtf30_lum:       "亮度通道 30% 对比度空间频率",
        mtf50_rgb:       "RGB 平均 50% 对比度空间频率",
        mtf30_rgb:       "RGB 平均 30% 对比度空间频率",
        edge_angle:      "检测到的边缘倾斜角度",
        edge_contrast:   "边缘 Michelson 对比度",
        sharpness_score: "综合清晰度评分 (0-100)",
        rois_detected:   "检测器发现的 ROI 数量",
        rois_valid:      "通过质量检查的 ROI 数量",
        delta_e_mean:    "平均色差 CIE76 (越小越好)",
        delta_e_max:     "最大色差 CIE76",
        delta_c_mean:    "平均色度差异",
        saturation_mean: "平均饱和度比 (vs 参考值)",
        k1:              "三阶径向畸变系数",
        smia_tv_pct:     "SMIA TV 畸变百分比",
        grid_coverage_fraction: "网格采样点横纵跨度乘积占原图面积的比例",
        distortion_type: "桶形 / 枕形 / 复合畸变",
        gamma:           "拟合 Gamma 值",
        contrast_ratio:  "白:黑对比度",
        dynamic_range_db:"动态范围 (dB)",
        wb_errors:       "各通道白平衡偏差",
        color_temp_k:    "估算色温 (K)",
        fx:              "焦距 x (像素)",
        fy:              "焦距 y (像素)",
        cx:              "主点 x",
        cy:              "主点 y",
        rms_error:       "重投影 RMS 误差",
    },

    ICONS: {
        sfr:            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 17l4-4 3 3 4-8 4 4 3-2"/></svg>',
        color:          '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/></svg>',
        distortion:     '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="3" y="3" width="18" height="18" rx="2"/><rect x="7" y="7" width="10" height="10" rx="1"/></svg>',
        step_chart:     '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="3" width="3" height="18" rx="1"/><rect x="10" y="8" width="3" height="13" rx="1"/><rect x="16" y="13" width="3" height="8" rx="1"/></svg>',
        white_balance:  '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="12" r="9"/><path d="M12 3v18M3 12h18"/></svg>',
        calibrate:      '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>',
    },

    createModuleCard(toolId, result) {
        const meta = this.MODULE_META[toolId] || { name: toolId, icon: "sfr" };
        const card = document.createElement("div");
        card.className = "module-card";

        const header = document.createElement("div");
        header.className = "module-card-header";
        const iconWrap = document.createElement("span");
        iconWrap.className = `card-icon ${meta.icon}`;
        iconWrap.innerHTML = this.ICONS[meta.icon] || this.ICONS.sfr;
        header.appendChild(iconWrap);
        const h3 = document.createElement("h3");
        h3.textContent = meta.name;
        header.appendChild(h3);
        if (result.message) {
            const msg = document.createElement("span");
            msg.style.cssText = "font-size:0.73rem;color:var(--text-muted);margin-left:auto;";
            msg.textContent = result.message;
            header.appendChild(msg);
        }
        card.appendChild(header);

        // 指标 — 只展示标量值，过滤掉大数组
        const metrics = result.metrics || {};
        const filteredMetrics = this.filterMetrics(metrics);
        if (Object.keys(filteredMetrics).length > 0) {
            const grid = document.createElement("div");
            grid.className = "metrics-grid";
            for (const [key, value] of Object.entries(filteredMetrics)) {
                const item = document.createElement("div");
                item.className = "metric-item";
                const label = document.createElement("div");
                label.className = "metric-label";
                label.textContent = this.formatLabel(key);
                const metricValue = document.createElement("div");
                metricValue.className = "metric-value";
                metricValue.textContent = this.formatValue(value);
                item.append(label, metricValue);
                const description = this.METRIC_TOOLTIPS[key];
                if (description) {
                    const descriptionEl = document.createElement("div");
                    descriptionEl.className = "metric-description";
                    descriptionEl.textContent = description;
                    item.appendChild(descriptionEl);
                }
                grid.appendChild(item);
            }
            card.appendChild(grid);
        }

        // 诊断图
        const plots = result.plots || {};
        if (Object.keys(plots).length > 0) {
            const grid = document.createElement("div");
            grid.className = "plots-grid";
            for (const [name, url] of Object.entries(plots)) {
                const item = document.createElement("div");
                item.className = "plot-item";
                const img = document.createElement("img");
                img.src = url; img.alt = name; img.loading = "lazy";
                img.addEventListener("click", () => this.openLightbox(url));
                item.appendChild(img);
                const lbl = document.createElement("div");
                lbl.className = "plot-label";
                lbl.textContent = this.formatLabel(name);
                item.appendChild(lbl);
                grid.appendChild(item);
            }
            card.appendChild(grid);
        }

        return card;
    },

    openLightbox(url) {
        const existing = document.querySelector(".lightbox-overlay");
        if (existing) existing.remove();

        const overlay = document.createElement("div");
        overlay.className = "lightbox-overlay";
        overlay.addEventListener("click", (e) => {
            if (e.target === overlay || e.target.classList.contains("lightbox-close")) overlay.remove();
        });
        overlay.innerHTML = `<img src="${url}"><button class="lightbox-close">&times;</button>`;
        document.body.appendChild(overlay);

        const onKey = (e) => { if (e.key === "Escape") { overlay.remove(); document.removeEventListener("keydown", onKey); } };
        document.addEventListener("keydown", onKey);
    },

    formatLabel(key) {
        return key.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    },

    /* 过滤掉大数组和内部细节，只保留有意义的汇总指标 */
    filterMetrics(metrics) {
        const SKIP_KEYS = new Set([
            "delta_l", "delta_a", "delta_b", "delta_e", "delta_c",
            "saturation", "lab_measured", "mean_rgb",
            "white_balance_errors", "dominant_channel",
        ]);
        const out = {};
        for (const [key, value] of Object.entries(metrics)) {
            if (SKIP_KEYS.has(key)) continue;
            if (Array.isArray(value) && value.length > 6) continue;
            if (typeof value === "object" && value !== null && !Array.isArray(value)) continue;
            out[key] = value;
        }
        return out;
    },

    formatValue(value) {
        if (typeof value === "number") {
            if (Number.isInteger(value)) return value.toString();
            if (Math.abs(value) < 0.001 || Math.abs(value) > 1e6) return value.toExponential(3);
            return value.toFixed(4);
        }
        if (Array.isArray(value)) return value.map(v => typeof v === "number" ? v.toFixed(3) : v).join(", ");
        if (typeof value === "object" && value !== null) return JSON.stringify(value);
        return String(value);
    },

    renderReport(markdown, container) {
        if (!markdown) return;
        if (typeof marked === "undefined") { container.textContent = markdown; return; }
        container.innerHTML = marked.parse(markdown);
        container.querySelectorAll('script,iframe,object,embed,form,style').forEach(n => n.remove());
        container.querySelectorAll('*').forEach(n => Array.from(n.attributes).forEach(a => {
            if (/^on/i.test(a.name) || (['href','src'].includes(a.name) && /^\s*(javascript|data):/i.test(a.value))) n.removeAttribute(a.name);
        }));
    },

    renderError(toolId, errText) {
        const box = document.createElement("div");
        box.className = "error-box";
        box.innerHTML = `<strong>${toolId}</strong>: ${errText}`;
        return box;
    },

    renderEmpty(message) {
        const div = document.createElement("div");
        div.className = "empty-state";
        div.innerHTML = `<svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="6" y="10" width="36" height="28" rx="3"/><circle cx="18" cy="22" r="4"/><path d="M6 34 l12-10 6 5 12-12 6 6"/></svg><p>${message}</p>`;
        return div;
    },

    addChatMessage(container, role, text) {
        const msg = document.createElement("div");
        msg.className = `chat-msg ${role}`;
        if (role === "ai") {
            this.renderReport(text, msg);
        } else {
            msg.textContent = text;
        }
        container.appendChild(msg);
        container.scrollTop = container.scrollHeight;
    },

    showTyping(container) {
        const el = document.createElement("div");
        el.className = "chat-typing";
        el.textContent = "正在思考";
        el.id = "chat-typing-indicator";
        container.appendChild(el);
        container.scrollTop = container.scrollHeight;
    },

    removeTyping() {
        const el = document.getElementById("chat-typing-indicator");
        if (el) el.remove();
    },
};
