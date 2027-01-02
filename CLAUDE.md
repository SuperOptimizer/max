# max: working notes for Claude

README.md says what max is and where things lie; docs/ holds one page for each part. This repository is public: what is pushed is out at once and cannot be called back.

- Work goes to main as it finishes, piece by piece: one result, tool, fix or page. Start from the newest origin/main; no standing branches.
- To land: `git fetch; git merge origin/main`, build what you touched (`sh build.sh ...`), run its test (tests/), run `sh tests/public.sh`, `git push origin HEAD:main`. Refused because main moved: fetch, merge, check, push again. Never force main.
- Before every push `sh tests/public.sh`: no key, no home folder, no address of a rented machine, no word of the private list (`sh tests/hooks.sh` puts it into git's pre-push hook). Diaries, plans, readings of writing and anything about accounts or money do not belong here.
- What may be learned from is not a matter of memory: every program asks tools/forbid.h (out/forbid; data/forbidden.tsv, data/heldout-ink.tsv). The highest-z third of the Grand Prize scrolls teaches nothing, ever; no synthetic ink; the ink net sees a cube of at most 2.5 mm.
- C is built with mcc (microc) against nwc; tests run without a graphics card (`MCUDA_BACKEND=cpu`).
- Never change or delete scan data. Downloaded files are untrusted: a folder of their own, no code run from them, nothing unpickled.
