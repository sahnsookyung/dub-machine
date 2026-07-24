import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const environment = loadEnv(mode, new URL(".", import.meta.url).pathname, "");
  const apiToken = environment.DUB_API_TOKEN?.trim();
  const apiPort = environment.DUB_API_PORT?.trim() || "8000";
  return {
    plugins: [react()],
    resolve: {
      alias: {
        worker_threads: new URL("./src/shims/worker_threads.ts", import.meta.url).pathname,
      },
    },
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: `http://127.0.0.1:${apiPort}`,
          headers: apiToken ? { Authorization: `Bearer ${apiToken}` } : undefined,
        },
      },
    },
  };
});
