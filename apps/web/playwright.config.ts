import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command:
        "DUB_DATA_ROOT=.test-data DUB_DATABASE_PATH=.test-data/app.sqlite3 DUB_MODEL_BACKEND=demo DUB_REQUIRE_API_TOKEN=true DUB_API_TOKEN=playwright-local-token uv run uvicorn apps.api.main:app --host 127.0.0.1 --port 8000",
      cwd: "../..",
      port: 8000,
      reuseExistingServer: true,
    },
    {
      command: "DUB_API_TOKEN=playwright-local-token npm run dev",
      cwd: ".",
      port: 5173,
      reuseExistingServer: true,
    },
  ],
});
