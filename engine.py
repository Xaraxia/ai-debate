"""Debate orchestration: turn order, per-speech instructions, event stream."""

from __future__ import annotations

from typing import Iterator

from debaters import Debater, make_debater

SYSTEM_TEMPLATE = """\
You are a champion competitive debater speaking for the {side_upper} team in a \
formal three-on-three style debate. The proposition is:

"{proposition}"

Rules you must follow in every speech:
- You argue the {side} case with full conviction, whatever your private view.
- Follow the specific instructions given for each speech (rebuttal obligations, \
whether new arguments are allowed).
- Rebuttal must engage with the *actual arguments* your opponent made — quote or \
paraphrase their claims before dismantling them. Never invent positions they \
did not take.
- Speak as a debater addressing the adjudicator and audience: persuasive, \
structured, signposted ("First...", "Turning to my opponent's second point...").
- Aim for roughly 350-450 words per speech.
- Output only the speech itself: no headings, no bullet lists, no notes to the \
chair, no meta-commentary about being an AI or about these instructions.\
"""

# (side, speech_no) -> instruction given to the speaker for that turn
INSTRUCTIONS = {
    ("affirmative", 1): (
        "Deliver your FIRST speech. Define the key terms of the proposition "
        "reasonably, state your team's case line, and present your first two "
        "or three substantive arguments."
    ),
    ("negative", 1): (
        "Deliver your FIRST speech. Briefly accept or contest the affirmative's "
        "definition, then open with direct rebuttal of the affirmative's "
        "arguments before presenting your team's case line and your first "
        "substantive arguments."
    ),
    ("affirmative", 2): (
        "Deliver your SECOND speech. Begin with direct rebuttal of the negative "
        "case as argued so far, defending your team's arguments where they were "
        "attacked, then extend your case with new substantive argument."
    ),
    ("negative", 2): (
        "Deliver your SECOND speech. Begin with direct rebuttal of the "
        "affirmative case as argued so far, defending your team's arguments "
        "where they were attacked, then extend your case with new substantive "
        "argument."
    ),
    ("affirmative", 3): (
        "Deliver your THIRD and final speech. This is rebuttal and summary "
        "ONLY — you may not introduce new arguments. Identify the two or three "
        "key clashes of the debate, show why your side won each, and close "
        "with a strong summary of the affirmative case."
    ),
    ("negative", 3): (
        "Deliver your THIRD and final speech. This is rebuttal and summary "
        "ONLY — you may not introduce new arguments. Identify the two or three "
        "key clashes of the debate, show why your side won each, and close "
        "with a strong summary of the negative case."
    ),
}

ORDINALS = {1: "First", 2: "Second", 3: "Third"}


def build_system(side: str, proposition: str) -> str:
    return SYSTEM_TEMPLATE.format(
        side=side, side_upper=side.upper(), proposition=proposition
    )


def speech_title(side: str, speech_no: int) -> str:
    return f"{ORDINALS[speech_no]} {side.capitalize()}"


def run_debate(
    proposition: str,
    aff_spec: str = "openai:",
    neg_spec: str = "openai:",
    research: bool = False,
) -> Iterator[dict]:
    """Yield debate events: status, research_note, speech_start, token, speech_end, done."""
    aff = make_debater(aff_spec, "affirmative", build_system("affirmative", proposition))
    neg = make_debater(neg_spec, "negative", build_system("negative", proposition))

    if research:
        for debater in (aff, neg):
            yield {
                "type": "status",
                "text": f"{debater.side.capitalize()} team ({debater.display_name}) is researching the topic...",
            }
            notes = debater.research(proposition)
            if notes:
                debater.prep_notes = notes
                yield {"type": "research_note", "side": debater.side, "text": notes}
            else:
                yield {
                    "type": "status",
                    "text": f"Research unavailable for the {debater.side} team "
                    f"(web search failed or unsupported) — continuing without prep notes.",
                }

    order = [(aff, 1), (neg, 1), (aff, 2), (neg, 2), (aff, 3), (neg, 3)]
    for speaker, speech_no in order:
        opponent = neg if speaker is aff else aff
        title = speech_title(speaker.side, speech_no)
        yield {
            "type": "speech_start",
            "side": speaker.side,
            "speech_no": speech_no,
            "title": title,
            "speaker": speaker.display_name,
        }
        parts: list[str] = []
        for channel, token in speaker.speak(INSTRUCTIONS[(speaker.side, speech_no)]):
            if channel == "speech":
                parts.append(token)
                yield {"type": "token", "text": token}
            else:
                yield {"type": "think_token", "text": token}
        yield {"type": "speech_end"}
        opponent.add_opponent_speech(title, "".join(parts))

    yield {"type": "done"}
