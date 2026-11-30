# Fonts

`../fonts.css` loads these self-hosted files (see DESIGN.md). Put them here:

| File | Family / weight |
|---|---|
| `GeneralSans-Light.woff2` | General Sans 300 (big KPI numbers) |
| `GeneralSans-Regular.woff2` | General Sans 400 (UI text) |
| `GeneralSans-Medium.woff2` | General Sans 500 (active pills, emphasis) |

General Sans comes from Fontshare (https://www.fontshare.com/fonts/general-sans) under the ITF Free Font License, which allows self-hosting. Keep the licence text next to the files.

JetBrains Mono (technical labels) comes from the `@fontsource/jetbrains-mono` package; it needs no file here.

If a file is missing, the page still works: `font-display: swap` keeps the fallback stack from `../tokens.css`.
