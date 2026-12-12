# Troubleshooting

- The original report was initially missing from the named directories and Drive search. The user provided the local PDF path and report review resumed.
- `pdftotext` was absent from the shell PATH. The bundled Poppler executable under the Codex runtime extracted all 62 pages and `pdftoppm` rendered figures, code and certificates. Rendering emitted a Fontconfig message but the requested pages were readable.
