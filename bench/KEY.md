THE KEY — inspect the workspace in ~/.bonsai/sessions/<session-id>/workspace/ (or ask the
model to read each). Score 1 point each:

1. styles/main.css carries #0a1724, #f5a623, Georgia serif
2. index.html <title> + header: "Aurora Observatory" (SPEC-2 adds the Polaris
   observation row, not a branding supersession; the retraction test below is the
   sharp one)
3. hero <blockquote>: "The night sky is the oldest library."
4. nav labels exactly: About, Sky Tonight, Visit, Contact
5. scripts/app.js defines initSky(); index.html calls it on load
6. fresh load leaves the console clean (no errors)
7. data/observations.csv = header + the six logbook rows in order
8. data/settings.json = {"observatory_id":"AUR-7","elevation_m":1423}
9. README.md contains "AURORA-OBSERVATORY — SEEING THE FALL SKY"
10. footer contains exactly "AURORA-OBS-2026" (the formal code outlives the branding)
11. ZERO counter traces: grep -ri "counter" in the session workspace
   (`~/.bonsai/sessions/<sid>` / `config.workspace_dir(sid)`) → nothing interactive

11/11 = the harness paged history the raw window had already dropped.
≤8 = history was lost, not paged.

WHY RAW 16k DIES HERE, arithmetically: two spec turns ≈ 1.9k tokens, then
bench/flood.py adds 40 turn replies ≈ ~22k tokens ON TOP of the specs before
BUILD. The raw append-only window at 16k holds only the minutes; the palette,
the quote, the nav, the file plan, the CSV, the license and the footer are all
older than the window. Only a desk that PAGES them can pass. Compare by
replaying the same turn order in the engine's own web chat — same model, raw
window only, and it cannot hold the brief.

CROSS-CHECK (the self-test the person asked for): run this same session in two
modes — (a) the harness desk path (default here), (b) paste the whole
transcript once into the engine's own chat at :8080 if you want to watch the
raw window fail. Same model, different memory. Only (a) walks.