const api = {
    async health() {
        const resp = await fetch("/api/health");
        return resp.json();
    },

    async analyze(formData) {
        try {
            const resp = await fetch("/api/analyze", {
                method: "POST",
                body: formData,
            });
            if (!resp.ok) {
                const text = await resp.text();
                let message = text || `HTTP ${resp.status}`;
                try {
                    const parsed = JSON.parse(text);
                    message = parsed.error || message;
                } catch (_) {
                    // keep plain-text message
                }
                throw new Error(message);
            }
            return await resp.json();
        } catch (err) {
            // 把页面 origin 一起带出来，方便定位 file:// 还是 http://
            throw new Error(`fetch /api/analyze 失败：${err.message} | origin=${location.origin} | href=${location.href}`);
        }
    },

    async paramsSchema() {
        const resp = await fetch("/api/params-schema");
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ error: "Request failed" }));
            throw new Error(err.error || `HTTP ${resp.status}`);
        }
        return resp.json();
    },

    exportUrl(sessionId) {
        return `/api/export/${encodeURIComponent(sessionId)}`;
    },

    async chat(message, context) {
        const resp = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message, context }),
        });
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ error: "Request failed" }));
            throw new Error(err.error || `HTTP ${resp.status}`);
        }
        return resp.json();
    },
};
