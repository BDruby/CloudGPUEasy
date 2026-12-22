// CloudGPUEasy OpenCode plugin
//
// On every OpenCode startup, fetch ready LLM deployments from the
// CloudGPUEasy Web console and register them as providers automatically.
// API keys rotate per deployment — with this plugin you never edit
// opencode.json by hand again: start a deployment, restart OpenCode,
// pick the model with /models.
//
// Install: copy this file to ~/.config/opencode/plugins/cloudgpueasy.js
// (OpenCode auto-loads local plugins from that directory).
//
// Env overrides:
//   CGE_CONSOLE_URL  console origin (default http://127.0.0.1:8765)
//   CGE_WEB_TOKEN    web token, only needed for the cloud-hosted console

export const CloudGPUEasyPlugin = async () => {
  return {
    config: async (config) => {
      try {
        const origin = (process.env.CGE_CONSOLE_URL || "http://127.0.0.1:8765").replace(/\/$/, "")
        const headers = {}
        if (process.env.CGE_WEB_TOKEN) headers["X-CGE-Token"] = process.env.CGE_WEB_TOKEN
        const resp = await fetch(`${origin}/api/deployments`, {
          headers,
          signal: AbortSignal.timeout(3000),
        })
        if (!resp.ok) return
        const data = await resp.json()
        const ready = (data.deployments || []).filter(
          (d) => d.app === "llm" && d.status === "ready" && d.api_key && d.model_alias,
        )
        if (!ready.length) return

        config.provider ??= {}
        ready.forEach((d, i) => {
          // First ready deployment keeps the stable id "cloudgpu";
          // extra parallel deployments get their own provider id.
          const id = i === 0 ? "cloudgpu" : `cloudgpu-${d.id.slice(-4)}`
          config.provider[id] = {
            npm: "@ai-sdk/openai-compatible",
            name: `CloudGPUEasy ${d.name}`,
            options: {
              baseURL: d.gateway_base_url || `${origin}/v1`,
              apiKey: d.api_key,
            },
            models: {
              [d.model_alias]: {
                name: `${d.preset_name || d.model_alias} (${d.name})`,
                limit: { context: d.ctx_size || 131072, output: 8192 },
              },
            },
          }
        })
        // Default to the first ready deployment unless user set a model
        // that is not one of ours.
        if (!config.model || String(config.model).startsWith("cloudgpu")) {
          config.model = `cloudgpu/${ready[0].model_alias}`
        }
      } catch {
        // Console not running — keep static config, never crash startup.
      }
    },
  }
}

export default CloudGPUEasyPlugin
