/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        dc: {
          rail: "#111620",
          bg: "#161b24",
          panel: "#1c222e",
          elevated: "#222938",
          border: "#2c3547",
          text: "#e2e8f0",
          muted: "#8b98ae",
          cyan: "#22d3ee",
          teal: "#14b8a6",
          amber: "#f59e0b",
          orange: "#f97316",
          green: "#22c55e",
          red: "#ef4444",
        },
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
