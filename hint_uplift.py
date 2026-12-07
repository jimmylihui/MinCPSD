"""Prompt template that places a note in the user turn, and the pattern that flags a rollout citing the note."""
import re

HINT = (
    "\n\nHere are notes on a correct approach to this problem:\n----\n{hint}\n----\n"
    "Solve the problem yourself, as if for the first time: work through every step in full "
    "and check your computations. Write entirely in your own voice and do not refer to the "
    "notes or to any given solution."
)
LEAK = re.compile(
    r"\b(?:the notes?|the hint|the summary|notes? (?:say|says|state|mention|suggest)|"
    r"(?:given|provided|above|correct) (?:solution|approach|notes?)|according to the)\b", re.I)
