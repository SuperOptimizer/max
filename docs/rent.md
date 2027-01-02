# Rented machines: `tools/rent`

Machines from vast.ai, rented by hand with one shell script: curl, ssh and awk are all it needs.

| file | what it does |
|---|---|
| `rent.sh` | offers, renting, the list, a command on a machine, its end, giving it back; the first lines say how |
| `check.sh`, `cardtest.cu` | is a rented machine sound? `take` runs them before it hands the machine over (two minutes) and gives a bad one back; `rent.sh check ID` at any time |
| `names.c` | does a file tell whose it is? Nothing goes to a machine before it has passed (`mcc -std=gnu23 -O2 tools/rent/names.c -o out/names`) |
| `sendmax.sh` | files and folders of this repo, each looked at by `names`, packed and sent |
| `gpu.sh` | a queue for the card at home |
| `solvebench.sh` | is a machine good at `uwk solve`? Two minutes |

    export RENT_MAX=2                               # dollars an hour for all machines together; without it nothing is rented
    sh tools/rent/rent.sh offers "RTX 5090" 1 30 80 # cheapest first
    sh tools/rent/rent.sh take OFFER LABEL 12       # rents it; it destroys itself after 12 hours, also when the computer at home is off
    sh tools/rent/rent.sh ssh ID 'nvidia-smi'
    sh tools/rent/rent.sh give ID

`tests/rent.sh` tries all of it against a stand-in for curl.

In December 2026 a coordinator written in Python stood here: it cut jobs into pieces, rented up to fifty cards by bid, replaced machines that were taken away and kept results in a private store on Hugging Face. It went with the work it was made for, and lies under the tag `last-with-python`.

## What it taught
- **Price:** the price of an hour over the card's speed decides, with traffic counted in. Bids lived from 2 to 41 minutes: worth it only for pieces of a few minutes.
- **A piece should take 3 to 15 minutes,** and what costs more than minutes to make is saved by a rename the moment it is done: a death then costs only the piece in hand.
- **Before a machine gets work** measure its line, its free memory and its processors: a host may hold back processors it has rented out. One that did took 200 to 400 s for a step that others do in 5.
- **An end set at vast.ai when renting was not kept** in January 2027; so `rent.sh` lets every machine destroy itself.
- **The store's list of names** takes 256 changes an hour, then none for an hour: many names go in one change.

## What may lie on a rented machine
They belong to strangers, who can read everything on them. Programs, public nets and scans, labels and results: yes. Never a key, a token, a password or a private ssh key, and nothing that names a person. An upload that needs a login is done by a verified machine that gets the login over ssh's stdin, in memory only.

`names` reads every file before it goes out, its name and all its bytes, for the words of a list kept outside the repo, home folders, mail addresses, keys and private notes. Archives, packed text and tables it refuses without a look inside.
## Several jobs on one machine
Keep the jobs' memory together 8 GB or more under the machine's.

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

## The check

It asks of the machine itself what the offer only promises: processors (work done by all of them against one), memory, disk (speed, and the same bytes back), the line, and all cards at once: nearly all memory written and read twice, the same sums over and over for 20 seconds, bit for bit, the speed at the end against the start, copies both ways.
The marks are in the environment (`CORES`, `MEM_GB`, `DISK_GB`, `NET_MBS`, ...: first lines of `check.sh`); set them to what the job needs. `cardtest` is built once, on Linux: `mcc -O2 cardtest.cu $MCCDIR/cuda/lib64/libcudart.a -o cardtest`; `SPOIL=mem|sum|copy` plants a fault, to see that it is found.
It does not find what shows only in hours, nor faults of a driver: a long run still saves often.
