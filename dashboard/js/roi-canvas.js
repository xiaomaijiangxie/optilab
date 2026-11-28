/**
 * ROI Canvas Selector — drag-to-draw rectangles on uploaded images.
 * Manages a fullscreen overlay with a canvas, pointer events, and multi-ROI state.
 */
const RoiSelector = (function () {
    "use strict";

    const COLORS = [
        "rgba(139,157,131,0.35)",
        "rgba(154,172,184,0.35)",
        "rgba(196,168,130,0.35)",
        "rgba(201,169,166,0.35)",
    ];
    const BORDER_COLORS = [
        "rgba(110,136,99,0.9)",
        "rgba(100,140,160,0.9)",
        "rgba(160,130,80,0.9)",
        "rgba(180,120,115,0.9)",
    ];

    let overlay, canvas, ctx;
    let img = null;
    let scale = 1;
    let offsetX = 0, offsetY = 0;
    let rois = [];
    let drawing = false;
    let startX = 0, startY = 0, curX = 0, curY = 0;
    let selectedIdx = -1;
    let onConfirm = null;
    let hintEl = null;

    function open(imageSrc, callback) {
        onConfirm = callback;
        overlay = document.getElementById("roi-overlay");
        canvas = document.getElementById("roi-canvas");
        hintEl = document.getElementById("roi-hint");
        ctx = canvas.getContext("2d");
        rois = [];
        selectedIdx = -1;

        img = new Image();
        img.onload = function () {
            overlay.hidden = false;
            fitCanvas();
            redraw();
            updateHint();
        };
        img.src = imageSrc;

        bindEvents();
    }

    function close() {
        overlay.hidden = true;
        unbindEvents();
        img = null;
        rois = [];
    }

    function fitCanvas() {
        const wrap = canvas.parentElement;
        const maxW = wrap.clientWidth - 32;
        const maxH = wrap.clientHeight - 32;
        scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
        canvas.width = Math.round(img.naturalWidth * scale);
        canvas.height = Math.round(img.naturalHeight * scale);
    }

    function redraw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

        // Draw existing ROIs
        for (let i = 0; i < rois.length; i++) {
            drawRoi(rois[i], i, i === selectedIdx);
        }

        // Draw current drag
        if (drawing) {
            const x = Math.min(startX, curX);
            const y = Math.min(startY, curY);
            const w = Math.abs(curX - startX);
            const h = Math.abs(curY - startY);
            ctx.fillStyle = "rgba(139,157,131,0.25)";
            ctx.fillRect(x, y, w, h);
            ctx.strokeStyle = "rgba(110,136,99,0.9)";
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 3]);
            ctx.strokeRect(x, y, w, h);
            ctx.setLineDash([]);

            // Size label
            const realW = Math.round(w / scale);
            const realH = Math.round(h / scale);
            if (realW > 10 && realH > 10) {
                ctx.font = "12px -apple-system, sans-serif";
                ctx.fillStyle = "#fff";
                ctx.fillText(`${realW} × ${realH}`, x + 4, y + h - 6);
            }
        }
    }

    function drawRoi(roi, idx, selected) {
        const x = roi[0] * scale;
        const y = roi[1] * scale;
        const w = (roi[2] - roi[0]) * scale;
        const h = (roi[3] - roi[1]) * scale;
        const colorIdx = idx % COLORS.length;

        ctx.fillStyle = COLORS[colorIdx];
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = selected ? "#fff" : BORDER_COLORS[colorIdx];
        ctx.lineWidth = selected ? 2.5 : 1.5;
        ctx.strokeRect(x, y, w, h);

        // Label
        ctx.font = "bold 11px -apple-system, sans-serif";
        ctx.fillStyle = "#fff";
        ctx.shadowColor = "rgba(0,0,0,0.5)";
        ctx.shadowBlur = 3;
        ctx.fillText(`ROI ${idx + 1}`, x + 5, y + 14);
        ctx.shadowBlur = 0;

        // Size
        const realW = roi[2] - roi[0];
        const realH = roi[3] - roi[1];
        ctx.font = "10px -apple-system, sans-serif";
        ctx.fillStyle = "rgba(255,255,255,0.7)";
        ctx.fillText(`${realW}×${realH}`, x + 5, y + h - 5);
    }

    function updateHint() {
        if (!hintEl) return;
        if (rois.length === 0) {
            hintEl.textContent = "在图片上拖拽绘制矩形，可画多个";
        } else {
            hintEl.textContent = `已选 ${rois.length} 个区域 | 点击选中，Delete 删除`;
        }
    }

    // --- Pointer events ---
    function onPointerDown(e) {
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        // Check if clicking existing ROI
        const hit = hitTest(x, y);
        if (hit >= 0) {
            selectedIdx = hit;
            redraw();
            updateHint();
            return;
        }

        selectedIdx = -1;
        drawing = true;
        startX = x;
        startY = y;
        curX = x;
        curY = y;
        canvas.setPointerCapture(e.pointerId);
    }

    function onPointerMove(e) {
        if (!drawing) return;
        const rect = canvas.getBoundingClientRect();
        curX = Math.max(0, Math.min(e.clientX - rect.left, canvas.width));
        curY = Math.max(0, Math.min(e.clientY - rect.top, canvas.height));
        redraw();
    }

    function onPointerUp(e) {
        if (!drawing) return;
        drawing = false;
        canvas.releasePointerCapture(e.pointerId);

        const x1 = Math.round(Math.min(startX, curX) / scale);
        const y1 = Math.round(Math.min(startY, curY) / scale);
        const x2 = Math.round(Math.max(startX, curX) / scale);
        const y2 = Math.round(Math.max(startY, curY) / scale);
        const w = x2 - x1;
        const h = y2 - y1;

        if (w > 8 && h > 8) {
            rois.push([x1, y1, x2, y2]);
            selectedIdx = rois.length - 1;
        }
        redraw();
        updateHint();
    }

    function onKeyDown(e) {
        if (overlay.hidden) return;
        if ((e.key === "Delete" || e.key === "Backspace") && selectedIdx >= 0) {
            e.preventDefault();
            rois.splice(selectedIdx, 1);
            selectedIdx = -1;
            redraw();
            updateHint();
        }
        if (e.key === "Escape") {
            close();
        }
    }

    function hitTest(px, py) {
        for (let i = rois.length - 1; i >= 0; i--) {
            const r = rois[i];
            const x = r[0] * scale, y = r[1] * scale;
            const w = (r[2] - r[0]) * scale, h = (r[3] - r[1]) * scale;
            if (px >= x && px <= x + w && py >= y && py <= y + h) return i;
        }
        return -1;
    }

    // --- Button handlers ---
    function onClear() { rois = []; selectedIdx = -1; redraw(); updateHint(); }
    function onCancel() { close(); }
    function onConfirmClick() {
        const result = rois.map(r => [...r]);
        if (onConfirm) onConfirm(result);
        close();
    }

    // --- Bind/unbind ---
    let bound = false;
    function bindEvents() {
        if (bound) return;
        bound = true;
        canvas.addEventListener("pointerdown", onPointerDown);
        canvas.addEventListener("pointermove", onPointerMove);
        canvas.addEventListener("pointerup", onPointerUp);
        document.addEventListener("keydown", onKeyDown);
        document.getElementById("roi-clear-btn").addEventListener("click", onClear);
        document.getElementById("roi-cancel-btn").addEventListener("click", onCancel);
        document.getElementById("roi-confirm-btn").addEventListener("click", onConfirmClick);
    }

    function unbindEvents() {
        bound = false;
        canvas.removeEventListener("pointerdown", onPointerDown);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerup", onPointerUp);
        document.removeEventListener("keydown", onKeyDown);
        document.getElementById("roi-clear-btn").removeEventListener("click", onClear);
        document.getElementById("roi-cancel-btn").removeEventListener("click", onCancel);
        document.getElementById("roi-confirm-btn").removeEventListener("click", onConfirmClick);
    }

    // --- Resize handling ---
    function onResize() {
        if (!img || overlay.hidden) return;
        fitCanvas();
        redraw();
    }
    window.addEventListener("resize", onResize);

    // Public API
    return { open, close, getRois: () => rois.map(r => [...r]) };
})();
