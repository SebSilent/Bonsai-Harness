#!/usr/bin/env python3
"""The context flood: N realistic meeting-minute turns through the live API.

Run AFTER the spec pastes, BEFORE build.txt — their total transcript then
crosses ~24k tokens, so a raw 16k window has already dropped the earliest
spec turns (the palette, the quote, the nav, the file plan, the license) by
the time the BUILD order arrives. The desk path pages what the pipeline
stored, so the same 16k window still builds the whole site.

Usage:
  .venv/bin/python bench/flood.py --turns 40 [--session <sid>] [--url http://127.0.0.1:8555]
"""
import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bonsai import tokens  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8555")
ap.add_argument("--session", required=True, help="the session id from the console")
ap.add_argument("--turns", type=int, default=40)
args = ap.parse_args()

PLACE = ("ridge, town hall, the gravel lot, the upper meadow, the north fence,"
         " the old gate, the pump house, the birch stand, the water tower,"
         " the county road, the boathouse, the boathouse yard, the south slope,"
         " the eastern clearing, the winter shed")
PEOPLE = ("Halvorsen, the surveyor; Marta, the bookkeeper; the two club elders;"
          " the county clerk; the electrician from town; the printer; the"
          " teacher from the Thursday class; the volunteer night driver")

def minutes(i: int) -> str:
    place = PLACE.split(", ")[i % len(PLACE)]
    who = PEOPLE.split("; ")[(i * 3) % len(PEOPLE)]
    year = 2019 + (i % 8)
    return (
        f"Meeting minutes, item {i}, recorded for the {place}. The committee met "
        f"over the usual matters and the minutes carry the shape of a long "
        f"argument that ended the way it started. {who} read the same figures as "
        f"last season and nobody moved to amend them, because the figures "
        f"concern the {place}'s budget and the budget has been settled since "
        f"{year}. The floor heard that the fall program keeps its six nights; "
        f"that the Thursday class still arrives at first dark; that the parking "
        f"lot is graded in October and never in June; that the telescope's "
        f"finder scope was re-greased in the spring and the grease is the good "
        f"kind this time. A letter from the county about the {place} sign was "
        f"tabled until the next meeting, which is how the county's letters about "
        f"the {place} always end. The treasurer reminded the room that the site "
        f"rebuild follows the brief exactly and that every requirement in it is "
        f"numbered; the chairman read the numbered list aloud in the order it "
        f"was written, which took time, which was the point. The club's lawyer "
        f"did not attend, but his letter about names was read in full and the "
        f"chairman said the naming question would be closed tonight with a "
        f"correction that reaches the pages after the minutes are flooded. The "
        f"session then heard from the {place}'s neighbours about the floodlights "
        f"on their shed; the committee voted to buy them a shield; the shield "
        f"budget line was crossed out and rewritten in pencil. The minutes "
        f"mention the {place} once more for the record and close. The item was "
        f"carried; the next meeting happens at the {place} again, as it has "
        f"since {year}.")

def main() -> None:
    c = httpx.Client(timeout=300)
    done = fail = 0
    for i in range(args.turns):
        text = minutes(i)
        try:
            with c.stream("POST", args.url + "/api/turn",
                          json={"session": args.session, "text": text}) as r:
                for _line in r.iter_lines():
                    pass
            done += 1
        except httpx.HTTPError as exc:
            print(f"turn {i} failed: {exc}"[:120], flush=True)
            fail += 1
    turn_tok = tokens.estimate_tokens(minutes(0))
    print(f"flooded {done}/{args.turns} turns (~{turn_tok} tok each; ~{turn_tok * args.turns} tok of minutes) — paste build.txt next")


if __name__ == "__main__":
    import runpy
    main()
