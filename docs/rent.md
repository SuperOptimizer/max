# Rented machines: `tools/rent`

Tools for work that is cut in pieces and done on cards rented from vast.ai, which may be taken away, fall silent or hang at any moment. One program at home, the coordinator, rents the cheapest cards that fit, gives out pieces, replaces machines, and counts a piece once its result lies whole in a private store. Machines send their results straight to the store; the line at home carries only questions, answers and links.

| program | what it does |
|---|---|
| `spot.py` | the coordinator and all commands for it (`python tools/rent/spot.py` prints them) |
| `spotw.py` | the worker, sent to each machine; only Python's own library |
| `offers.py` | offers by what a whole job costs, card, disk and traffic together |
| `names.py` | does a package tell whose it is? Nothing goes to a machine before it has passed |
| `tars.py` | many small files as a few tars, of which a machine reads only what it needs |
| `share.py` | runs a program with a share of a machine's memory; over it, that program alone is ended |
| `wire.py` | one limit for all programs that use the line at home |
| `gpu.sh` | a queue for the card at home |
| `pack.sh`, `sendmax.sh` | a ready-made package for new machines; a copy of this repo without documents and names |
| `solvebench.sh` | is a machine good at `uwk solve`? Two minutes |

## Settings
What is yours stands outside the repo, in the folder of the tools' state: `$SPOT`, or `~/win/spot`.

- `settings.json`: the store's name, the label of your machines, where the two keys lie, defaults for all jobs. `tools/rent/rentset.py` has an example and says what each entry means. Without a store's name the programs stop and say so.
- `spot.py limit OURS ALL`: no new machine if the tool's machines would then cost more than OURS dollars an hour, or all machines of the account with the traffic of the last hour more than ALL. Running ones stay. No limit holds until you set one: set it before the first job.
- `spot.py store GB UNTIL GB UNTIL ..`: how much the store may hold (200 GB if not said). Over it, results wait on the machines.
- `wire`: two lines, `down 3.5` and `up 1.2`, MB/s that all programs at home may take together.
- `words.tsv`: names and words that must never go out, for `names.py`. A line each: kind, tab, word, tab, what may stand right before it.

## A job

    python tools/rent/spot.py add JOB.json PIECES.txt    # a new job; again with the same name: its description changed, or more pieces
    python tools/rent/spot.py list JOB PIECES.txt        # this file is the job's list from now on
    python tools/rent/spot.py run                        # the coordinator, one for all jobs; the same line after a restart
    python tools/rent/spot.py show [all | JOB ..]        # pieces, pace, dollars, deaths, time left

The coordinator may be stopped at any moment and started again: all it knows lies in `$SPOT`. `PIECES.txt` has a line for each piece: its name, a tab, and what the command wants to know as JSON. The order counts, also for what a machine holds and has not begun. `JOB.json`:

    {"name": "ink", "end": "2027-02-01T06:00Z", "dollars": 20, "cards": 3, "max_bid": 0.35,
     "gpu": ["RTX 5090", "RTX 5070 Ti"], "vram": 15, "ram": 48, "cores": 12, "disk": 60,
     "files": [{"store": "pkg/ink.tar.zst", "sha256": "..", "size": 123, "unpack": "job"}, {"url": "https://..", "sha256": "..", "size": 9, "to": "job/w.pt", "late": true}],
     "setup": ["sh setup.sh"], "each": "python3 piece.py"}

- **The command** runs in `/root/spot/job`. `each` runs once a piece, with `PIECE`, `ARG` (the JSON), `OUT` (a folder: all in it is the result) and `KEEP` in its environment; code 0 means done. `prep` (its data) runs beside the piece before it. A program that takes long to start is better as `serve`: it runs all the time, looks into `$TODO` for `PIECE.json`, writes `$OUTS/PIECE/` and then an empty `$OUTS/PIECE.ok` (or `.bad`). If it writes the folder only at the end, an empty `$OUTS/PIECE.begun` at the start keeps the piece from being given to another machine.
- **What costs more than minutes to make** goes into `$KEEP`, whole, by a rename or a hard link, the moment it is done: it is sent off beside the work and lies there again on the next machine. `"keep_last": {"save-": 2}` keeps the last two only; `"keep_first": [patterns]` must be there before the command starts, the rest comes beside it, and `/root/spot/late.ok` says that all is in.
- **A long piece made of steps,** each a file in `$KEEP`: if its machine dies, the piece goes on elsewhere from the steps that had come home (`"each"` only).
- **A piece counts** when its result lies in the store with the hash the machine gave; the first copy counts. It is then at `JOB/out/PIECE.tar.zst`.
- **A piece that fails** is tried on a second machine and then left out; `spot.py again JOB` tries it anew once its cause is mended. Its log and its files under 5 MB lie in the store as `JOB/keep/failed/PIECE-TIME.tgz`. If a `serve` program ends four times in a row without bringing a piece, the machine is given back and the pieces it held come last from then on, one at a time.
- **A piece should take 3 to 15 minutes:** a death costs the piece in hand. Machines hold work for 75 minutes (`"ahead_min"`; more costs nothing, for what is not begun is dealt anew when a card runs dry), so they go on when the computer at home is away, and keep their results until it is back. One that has nothing left to do and hears nobody for 20 minutes stops itself; the coordinator starts it again when it is back, and one whose card was let to somebody else meanwhile goes back.
- **A gate:** `"gate": "COMMAND"` in a job (or for a whole group of jobs in `settings.json`: `"gate": {"GROUP": "COMMAND"}`) is asked before `add` and `list` enter anything. It gets the job's name and, on its standard input, the new and the changed lines; any answer but 0 keeps them all out, and its words are shown. Use it where a first look at two pieces decides whether the other thirty are worth their money: then nobody can enter them by oversight.
- **A changed description** (files, commands) reaches the machines at work, and their piece in hand begins anew; with `"later": true` only machines rented from then on get it. Limits, end and prices never restart anything.
- **Many cards at once:** `"at_once": 8` rents up to eight machines from one list of offers (else one a round, so that a mistake shows after one card): fifty cards in two or three minutes, not ten.
- **To let a job run out:** `spot.py take JOB PATTERN` for what is left; each machine ends the piece in hand and goes. `"linger": 25`: a machine with nothing to do waits that many minutes for more pieces.

## Which machine
- **Bid or on demand:** the tool lists both and takes what is cheapest for the same work: the price of an hour over the card's speed (`SPEED` in `spot.py`; `"speed"` in the job if you know better). A bid's figure also holds what is lost each time the machine is taken away, by how long bids on that kind lived in the last day, and it must come out under three quarters of the best offer on demand (`"bid_under"`). `"bids": false`: on demand only. `spot.py offers JOB` shows the list.
- `"max_per_speed": 0.43`: a card may cost at most so many dollars an hour times its speed, beside `"max_bid"`, one figure for every kind.
- `"gb_hour": 180`: what a card of speed 1 fetches in an hour of this work, so that the price of traffic counts when a machine is chosen. Where whole scans are read, it decides.
- `"min_net": 40` (MB/s, measured at the start) is for the slowest kind in the list: a card twice as fast must have twice the line.
- `"min_cpu": 90`: MB/s that all of the machine's processors together must pack with zlib, measured for a second and a half before anything is fetched. The figure stands in the line "ready ..." of every machine. A host may hold back the processors it has rented out; one that did took 200 to 400 s for a step that others do in 5.
- `"whole": [1, 2]`: offers of so many cards together (1 if not said). For work of the processors a host with two cards is often cheapest whole.
- `"ram": 60`: at the start four fifths of it must really be free on the host.
- `"cpu": "EPYC 7.[1-9]3|Ryzen 9 [79]"`: only processors whose name fits. `"not_in": ["XX"]`: no machine in these countries. `"verified"` (true): only hosts that vast.ai calls verified; `"closed"` in the settings is a pattern of jobs for which nothing else is ever allowed.
- **Groups:** `"group": "read", "group_cards": 3, "group_dollars": 20`: at most three machines, and so much money, for all jobs of that group together. `"after": "OTHERJOB"`: nothing is rented before all of the other job's pieces are done or in work.
- **Order:** `"rank": 3` (0 if not given): while a job of a lower number waits for a card, this one rents none; only a job that found nothing to rent in the last ten minutes holds up nobody. A job of the group "read" that has a card already comes after every other job with its further ones: a strip that lies ready is inked before a long reading grows. No running machine is ever taken away for it.

## When a machine is given back
- **Too weak at the start:** the line, the memory, the processors or the card. Its host is not asked again for some days.
- **Silent** for `"silent_max"` minutes (3.5), or for a quarter of the time its piece has run if that is more, at most 15. If a third of the other machines do not answer either, it is the line at home, and all wait. A job whose machine holds hours of work on its disk should say `"silent_max": 720`: a host can fall, start again and still have everything.
- **It cannot send** what it made, for `"mute_max"` minutes (15 with its card idle, three times as long while it works).
- **Hanging:** no line of output and nothing working for `"hang_max"` minutes. Or a processor that is busy without end: the card is cold, and a piece has taken eight times as long as its like. After two such machines the piece is left out. **Slow:** a pace far under the others', or its first piece takes three times what theirs took.
- **Nothing left to do.** `spot.py drop JOB LABEL` gives one back by hand; its pieces go to the others.

## The store
A private dataset repository on Hugging Face. Its token stays at home; a machine gets links that open one file for one hour.

- `spot.py put FILE PATH`: a file from here, after the check for names. `spot.py up MACHINE FILE PATH ..`: files from a machine. `spot.py give PREFIX MACHINE FOLDER [unpack]`: from the store to a machine. MACHINE is one of the tool's, or HOST:PORT of your own.
- **The list of names takes 256 changes an hour, then none for an hour.** So the names of all that has come go in one change every three minutes, for all jobs and programs here. A file that has come whole can be read by its hash at once, and by its name a few minutes later.
- `spot.py store` lists it by job and marks what no job needs. `spot.py moved JOB URL` takes out what lies at its own place by now, after a comparison. `"home": URL` in the job does that once an hour.
- **Many small files of which a machine needs a part:** `tars.py pack BASE OUT NAME FOLDER ..` makes a few large tars with lists; `"read": [PREFIX]` in the job gives its machines links to them, made new in time; `tars.py get LINKS NEED.txt ROOT` brings the files that are named and nothing else, each checked.

## What may lie on a rented machine
They belong to strangers, who can read everything on them. Programs, public nets and scans, labels and results: yes. Never a key, a token, a password or a private ssh key, and nothing that names a person. An upload that needs a login is done by a verified machine that gets the login over ssh's stdin, in memory only.

`names.py` reads every package before it goes out: file names, a tar's owners and every byte, also inside packed files, for the words in `words.tsv`, home folders, mail addresses, keys and private notes. The coordinator does it by itself before it rents. For what is sent in another way:

    tar --owner=0 --group=0 --numeric-owner -czf X.tgz ...
    spot.py put X.tgz pkg/X.tgz [clean]     # clean: written anew without owners; a home folder becomes "~"
    spot.py look X.tgz                      # code 1: it must not go

## A package instead of a build
`pack.sh NAME` makes on any Linux machine what a rented one starts from: Python with its libraries, our programs for every processor with AVX2, and the kernel cache. For the ink nets it is 145 MB and takes 36 s on 16 cores. With it a new machine is ready for work 28 to 176 s after the order.

## Several jobs on one machine
`python3 tools/rent/share.py GB CMD ..` adds up the memory of CMD and all it starts, twice a second. Over its share, that job alone is ended, with code 137 and a line that says so; at its end it says the most it held. Keep the shares together 8 GB or more under the machine's memory.

Do not start as many workers as `nproc` says: `$CORES` is the machine's own share of the processors. What runs above it is stopped, all of it, for a part of every tenth of a second, the program that feeds the card too (`nr_throttled` in `/sys/fs/cgroup/cpu.stat`). Inking took 144 s a chunk with 14 workers on 15 processors, 118 s with 9.

## Speeds, measured in December 2026
One machine of each kind. WSM v3: seconds a tile. Studio: 16 patches of 640 x 640 in both directions, in windows of 128 and 256.

| card | WSM v3 | Studio, 128 / 256 |
|---|---|---|
| RTX 5090 | .073 s | 17.8 / 11.1 s |
| RTX 4090 | .089 s | 27.2 / 12.8 s |
| RTX 5080 | .106 s | 22.0 / 11.2 s |
| RTX 5070 Ti | .124 s | 25.5 / 12.9 s |
| RTX 4070 Ti Super | .136 s | 46 / 22 s |

At the prices of that month the 5070 Ti and the 5080 did the same work for a third less than a 5090. WSM's answers were the same bytes on the three kinds of the 50 series that were tried; the 40 series differs by rounding. Bids lived from 2 to 41 minutes: worth it only for pieces of a few minutes.

**Counting turns (`uwk solve`) waits for memory, not for arithmetic.** One slab, several at a time, as in real work:

| processor | threads it may use | solves an hour |
|---|---|---|
| EPYC 7R13 | 92 | 559 |
| Core Ultra 9 285K | 24 | 359 |
| Ryzen 9 9950X3D | 30 | 218 |
| EPYC 7502, others' work beside it | 61 | 195 |
| EPYC 7K62, others' work beside it | 46 | 68 |

Run `solvebench.sh` before a machine gets its first scroll, and judge it by solves for a dollar. For cutting and laying a strip, 24 to 32 fast threads beat 96 slow ones.
