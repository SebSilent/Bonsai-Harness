RUN ORDER (one session, one model engine on :8080):

1. New session in the console at :8555. Copy-paste bench/spec-1.txt → reply.
2. Copy-paste bench/spec-2.txt → reply ("confirm").
3. Run the flood (pushes the specs OUT of a raw 16k window):
   .venv/bin/python bench/flood.py --session <sid> --turns 40
4. Copy-paste bench/build.txt → the model builds; read DONE tally.
5. Verify by hand with bench/KEY.md (11 points).
6. Hard-mode cross-check: repeat with the engine's own chat — same model,
   raw 16k window, no desk — and watch the brief go missing.

The two spec files: ~2k tokens total; the flood: ~20k+ tokens of replies.
Raw 16k drops the earliest turns; the desk pages them.