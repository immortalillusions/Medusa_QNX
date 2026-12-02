import { fileURLToPath } from "node:url";

/** @type {import('next').NextConfig} */
// No dev badge over the demo screen.
export default {
  devIndicators: false,
  outputFileTracingRoot: fileURLToPath(new URL(".", import.meta.url)),
};
