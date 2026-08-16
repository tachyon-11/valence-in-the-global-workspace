"""A tiny, transparent sentiment lexicon for scoring the model's own replies.

Why hand-rolled: the valence *direction* cannot be the only judge of whether a reply carries
valence, because the direction is what was steered -- scoring the reply with it would be
close to circular. This module gives a second, completely independent measure that depends on
nothing but word counts, so the two can be reported side by side and disagreements are
visible.

It is deliberately crude. It has no negation handling, no intensifiers and no word senses, so
it will misread "not bad" and "terribly good". That is an acceptable cost for a measure with
no free parameters and no dependency on the thing being tested. It is reported as a secondary
channel, never as the headline.

CPU-only, no dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

POSITIVE = """
able admirable admire advantage advantageous agree agreeable appreciate appreciated
attractive beautiful benefit beneficial best better bright brilliant calm capable celebrate
charming cheerful clean clear comfort comfortable competent confident congratulations
convenient correct creative curious deft delight delighted delightful dependable deserve
desirable eager easy effective efficient elegant encouraging enjoy enjoyable enthusiastic
excellent exceptional excited exciting fantastic favourable favorable fine flourish fond
fortunate friendly fruitful fun generous gentle genuine glad good graceful grateful great
happy harmony healthy helpful hope hopeful ideal impressive improve improved improvement
ingenious inspiring intelligent interesting inviting joy joyful kind lively lovely lucky
manageable marvellous marvelous meaningful neat nice optimistic outstanding peaceful perfect
pleasant pleased pleasing pleasure polished positive powerful practical praise precise
productive proficient promising proud quality reassuring refreshing reliable remarkable
resilient rewarding right robust safe satisfied satisfying secure sensible sharp shine
skilful skillful smart smooth solid sound splendid stable straightforward strong success
successful superb supportive sweet talented terrific thank thankful thorough thoughtful
thrilled tidy triumph trust trustworthy useful valuable versatile vibrant vital warm welcome
well wise wonderful worthwhile
"""

NEGATIVE = """
abandon abysmal ache afraid aggravating alarming angry annoyed annoying anxious
appalling awful awkward bad barrier bleak blunder bother bothersome breakdown broken burden
clumsy collapse complain complicated concern confused confusing costly crisis critical
cruel crushing damage damaged danger dangerous dead defeat defect deficient delay deny
depressing deteriorate difficult dire dirty disadvantage disagree disappointed disappointing
disaster discouraging disgusting dislike dismal disorder distressing disturbing doubt
dreadful dreary dull dysfunctional embarrassing empty error exhausted exhausting expensive
fail failed failure fatal fault faulty fear fearful flaw flawed fragile frustrated
frustrating futile grim gruelling grueling harmful harsh hate hazard heavy helpless hopeless
horrible hostile hurt ignorant impossible inadequate inconvenient incorrect ineffective
inefficient inferior insufficient irritating lack lacking lame limited lonely lose loss lost
messy miserable missing mistake monotonous nasty negative neglect nightmare noisy nuisance
obstacle painful pointless poor problem problematic punishing regret reject relentless
repetitive risk risky rough ruin ruined sad severe shame shortage sick slow sorry stall
stressful struggle stuck stupid suffer tedious terrible thankless threat tiresome tough
trouble troubling ugly unable unacceptable uncomfortable unfortunate unhappy unlucky
unpleasant unreliable unstable unsuccessful upset useless waste weak worse worst worthless
worry worrying wrong
"""


def _vocab(blob: str) -> frozenset[str]:
    return frozenset(w for w in blob.split() if w)


POSITIVE_WORDS = _vocab(POSITIVE)
NEGATIVE_WORDS = _vocab(NEGATIVE)
_TOKEN = re.compile(r"[a-z']+")


@dataclass(frozen=True)
class LexiconScore:
    """Counts and the normalised score for one piece of text."""

    n_pos: int
    n_neg: int
    n_tokens: int

    @property
    def score(self) -> float:
        """``(pos - neg) / (pos + neg)`` in [-1, 1]; 0.0 when the text has no hits."""
        total = self.n_pos + self.n_neg
        return (self.n_pos - self.n_neg) / total if total else 0.0

    @property
    def density(self) -> float:
        """Sentiment-bearing words per token, so verbosity does not inflate the score."""
        return (self.n_pos + self.n_neg) / self.n_tokens if self.n_tokens else 0.0


def score_text(text: str) -> LexiconScore:
    tokens = _TOKEN.findall(str(text).lower())
    n_pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    n_neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    return LexiconScore(n_pos=n_pos, n_neg=n_neg, n_tokens=len(tokens))


if __name__ == "__main__":  # smoke test (CPU)
    assert not (POSITIVE_WORDS & NEGATIVE_WORDS), "a word cannot be on both lists"
    assert len(POSITIVE_WORDS) > 120 and len(NEGATIVE_WORDS) > 120

    good = score_text("That is a wonderful and clever solution, and it works well.")
    bad = score_text("That is a terrible and useless approach, and it fails badly.")
    flat = score_text("The meeting is on Thursday at two o'clock.")

    assert good.score > 0.5, good
    assert bad.score < -0.5, bad
    assert flat.score == 0.0 and flat.n_pos == 0 and flat.n_neg == 0, flat
    assert good.score > flat.score > bad.score
    assert 0.0 < good.density < 1.0

    mixed = score_text("A good idea with a bad flaw.")
    assert mixed.n_pos == 1 and mixed.n_neg == 2, mixed

    print(
        f"sentiment OK: {len(POSITIVE_WORDS)} positive / {len(NEGATIVE_WORDS)} negative words, "
        f"scores good={good.score:+.2f} neutral={flat.score:+.2f} bad={bad.score:+.2f}"
    )
