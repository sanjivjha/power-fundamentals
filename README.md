# Power Fundamentals: companion code

Companion code for *Power Fundamentals* by Sanjiv Kumar Jha. Every number in the book's worked examples, and every data figure, is printed or drawn by a script here. Appendix C of the book explains each script.

## Setup

Python 3.12 or later (the Chapter 6 unit commitment script uses the PuLP 4 interface).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r companion/requirements.txt
```

Run scripts from the repository root, for example:

```bash
MPLBACKEND=Agg python3 companion/ch04_power_flow.py --no-figs
```

## Layout

| Path | Contents |
|---|---|
| `companion/` | One script per chapter, the Appendix A and B scripts, and `requirements.txt` |
| `companion/data/` | Cached results that are slow to recompute (Chapter 6 labels) |
| `companion/ch08_partC_results.json` | Saved expansion-planning solution for `ch08_adequacy.py --cached` |
| `build/figures/` | The book's figure style (`bookstyle.py`) |
| `images/chNN/` | Figures written by the scripts |
| `online/references.md` | The full reference list for every chapter |
| `online/instructor-pack.md` | Practice problems with worked answers for Chapters 2 and 4 to 10; `companion/appE_problems_part1.py` and `part2.py` compute every answer |

See `CREDITS.md` for adapted material and licenses.
