"""Current authority from exact sources: decisions, corrections and open work.

Every item is an exact sentence span of one stored occurrence. The rules are
deliberately legible:

* Who said it decides what it can be. A person's messages can decide; an
  assistant can only propose; a tool can only observe; a generated summary
  is never authority. Machine-injected prompts (scheduled wakeups, peer
  messages) are host text, not user decisions.
* Questions never decide. "Should we use MySQL?" changes nothing.
* An explicit correction ("actually", "instead of", "not X but Y", "switch
  from X to Y") supersedes the earlier items it overlaps, however often those
  were repeated. Without a correction marker, a later decision on the *same
  named slot* ("the deploy target is ...") replaces the earlier value and is
  flagged as a change; unrelated later text supersedes nothing.
* History is not a decision ("we used to use X"): a sentence about how things were states nothing about now and
  replaces nothing, whatever else it says ("... and it was unreliable"). Only what follows its turn to the present
  ("..., but we moved to Render", "..., now it is 12") is read as a statement of how things stand.
* A user's short affirmation right after an assistant proposal accepts that
  proposal; the acceptance is the user's span, the proposal stays the
  assistant's words.

Superseded items are kept with their successor so the transition stays
visible.
"""

from __future__ import annotations

import functools
import heapq
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Sequence

from lavett import applicability as app
from lavett.text import STOPWORDS, fold, sentences, stem, terms
from lavett.util import memo


class _Lazy:
    """A regular expression compiled on first use: the hook process, which needs few of them, does not pay for
    compiling the rest (the indexing rules are used by the background worker)."""

    __slots__ = ("_args", "_compiled")

    def __init__(self, pattern: str, flags: int = 0):
        self._args = (pattern, flags)
        self._compiled = None

    def __getattr__(self, name: str):
        if self._compiled is None:
            self._compiled = re.compile(*self._args)
        return getattr(self._compiled, name)

USER_AUTHORITY = frozenset({"user", "user-reply"})
DECIDING_KINDS = frozenset({"decision", "instruction", "constraint", "rejection", "preference", "correction",
                            "accepted"})
STATE_KINDS = DECIDING_KINDS | {"statement", "proposal", "goal", "todo", "done", "question", "accepted",
                               "observation", "issue", "query"}

_I = re.I
CORRECTION = re.compile(
    r"\b(actually|correction|scratch that|change of plans?|i was wrong|that'?s (?:wrong|incorrect|not right|outdated)|"
    r"instead of|instead|rather than|no longer|on second thought|changed? (?:my|our) minds?|we changed|"
    r"forget (?:what i said|that|the)|replace[sd]? .{1,60}? with|switch(?:ed|ing)? (?:back )?(?:from .{1,60}? )?to|"
    r"mov(?:e|ed|ing) (?:from .{1,60}? )?to|migrat(?:e|ed|ing) (?:from .{1,60}? )?to|update:|revised?:|"
    r"not .{1,60}?,? but\b|correct(?:ed)? (?:value|answer|version|estimate|figure|number) is|"
    r"(?:was|is|were|are) (?:wrong|incorrect|outdated|mistaken|a mistake|not (?:true|right|correct))|"
    r"contradict(?:s|ed)?|turned out|no longer (?:true|valid|accurate|the case|current|applies)|superseded|"
    r"(?:is|was|are|were) (?:not|no longer) (?:reliable|accurate|valid|correct|true|supported|right)|unreliable|"
    r"overstated|does(?:n'?t| not) hold(?: up)?|not (?:a )?(?:reliable|valid) (?:estimate|number|figure|result)|"
    r"treat .{1,60}? as (?:current|superseded)|egentligen|istället|ändra(?:t)? till)(?:\b|(?<=:))", _I)
DECISION = re.compile(
    r"^(?:ok(?:ay)?,?\s+)?(?:so\s+)?(?:let'?s|let us|we(?:'ll| will| shall| are going to| decided| chose| agreed| go with| use)|"
    r"i(?:'ve| have)? decided|i(?:'ll| will) go with|i choose|i pick|decision:|decided:|final:|go with|use|pick|choose|"
    r"keep|adopt|switch to|move to|migrate to|from now on|going forward|the plan is|plan:|we(?:'re| are) using|"
    r"make (?:it|this|that|the)|set|change|rename|call it|deploy (?:to|on)|target|vi (?:kör|använder|ska)|använd|kör)"
    r"(?:\b|(?<=:))", _I)
INSTRUCTION = re.compile(
    r"^(?:please\s+)?(?:then\s+|so\s+|now\s+)?(?:add|remove|delete|fix|write|create|update|rename|move|run|build|test|"
    r"implement|refactor|make|ensure|keep|avoid|don'?t|do not|never|always|stop|start|put|replace|convert|install|"
    r"configure|document|commit|check|verify|send|open|show|list|explain|summari[sz]e|review|block|cut|try|treat|"
    r"protect|focus|practi[cs]e|say|break|split|batch|schedule|plan|prioriti[sz]e|limit|reduce|increase|drop|skip|"
    r"ask|call|email|book|buy|pay|read|learn|record|track|measure|compare|choose|pick|go|wait|rest|sleep|walk|"
    r"remember|note|tell|share|prepare|finish|ship|release|deploy|merge|revert|backup|restore|clean|lägg till|"
    r"ta bort|fixa|skriv|gör|kör|använd)\b", _I)
CONSTRAINT = re.compile(
    r"\b(must(?:n'?t| not)?|never|always|do not|don'?t|cannot|can'?t|only (?:use|allow|run)|required?|mandatory|"
    r"no more than|at most|at least|forbidden|not allowed|is allowed|under no circumstances|make sure|"
    r"får inte|måste|aldrig|alltid)\b", _I)
REJECTION = re.compile(
    r"\b(don'?t use|do not use|not use|stop using|avoid|drop(?:ped)?|ruled out|reject(?:ed)?|won'?t use|we won'?t|"
    r"abandon(?:ed)?|no longer (?:use|using)|get rid of|remove the|not (?:going|gonna) to use|discard(?:ed)?|"
    r"doesn'?t work|didn'?t work|failed|is broken|använd inte)\b", _I)
GOAL = re.compile(
    r"^(?:goal:|the goal is|our goal|my goal|i want(?: to)?|we want(?: to)?|we need to|i need to|the aim is|aim:|"
    r"objective:|target:|the point is|i'?m trying to|we'?re trying to|mål:|jag vill|vi vill|vi behöver)(?:\b|(?<=:))", _I)
TODO = re.compile(r"\b(todo|to-do|next steps?:?|still (?:need|needs|have) to|remaining:?|pending|later(?:,)? we|"
                  r"follow[- ]up|we should also|left to do|not yet done|kvar att göra)\b", _I)
DONE = re.compile(r"\b(done|fixed|completed?|finished|resolved|merged|shipped|works now|is working now|"
                  r"passes now|all tests pass|deployed|solved|(?:is|are|seems?) stable now|stable now|"
                  r"no longer (?:an issue|a problem|failing|broken)|klart|fixat)\b", _I)
PREFERENCE = re.compile(r"\b(i prefer|i'?d prefer|i like|i don'?t like|i dislike|i hate|please always|"
                        r"please never|my preference|i'?d rather|jag föredrar)\b", _I)
QUESTION_START = re.compile(r"^(?:what|how|why|when|where|which|who|whom|whose|should|shall|can|could|would|will|"
                            r"is|are|am|do|does|did|have|has|had|may|might|any idea|vad|hur|varför|när|var|vilken|"
                            r"ska vi|kan vi|borde)\b", _I)
HISTORICAL = re.compile(r"\b(used to|previously|earlier we|originally|in the past|at first|initially|we had been|"
                        r"was using|were using|back then|tidigare)\b", _I)
# Where a sentence about the past turns to the present ("We used to deploy on Heroku, but we moved to Render").
PRESENT_TURN = re.compile(r"\b(?:but|now|however|instead|then|today|these days|nowadays|since then|no longer|"
                          r"any ?more|from now on|going forward)\b", _I)
# After such a turn the sentence may still only describe how things were ("..., but crash reports were unreliable"):
# a past state, unlike a past event whose result holds ("..., but it was replaced by Render"), with no word of now.
PAST_STATE = re.compile(r"\b(?:was|were|wasn'?t|weren'?t|had been)\b(?!\s+(?:\w+ed|taken|gone|done|given|sent|cut|"
                        r"put|set|made|built|sold|left|kept|held|told|shown|chosen|withdrawn)\b)", _I)
PRESENT_WORD = re.compile(r"\b(?:now|today|these days|nowadays|no longer|any ?more|from now on|going forward|is|are|"
                          r"isn['’]?t|aren['’]?t|it['’]s|we['’]re|they['’]re|has|have|will)\b", _I)  # ("were" is not "we're")
HYPOTHETICAL = re.compile(r"^(?:if|maybe|perhaps|possibly|what if|in case|suppose|kanske|om)\b", _I)
# A go-ahead that names nothing of its own. Its object, when it has one, is a pronoun for what was just proposed
# ("do it", "do that", "go with that"): "Yes, do that." accepts as "Yes, let's do that." does.
AFFIRM = re.compile(r"^\s*(?:(?:yes|yep|yeah|sure|ok(?:ay)?|alright|all right|sounds good|go ahead|"
                    r"go for (?:it|that)|do (?:it|that|this|so)|go with (?:it|that|this)|approved?|lgtm|agreed|"
                    r"that works|perfect|great|please do|let'?s (?:do|go with) (?:it|that|this|so)|ja|kör|gör det)"
                    r"\b[\s!.,]*)+(?:please|thanks|thank you)?[\s!.]*$", _I)
NEGATED_CHANGE = re.compile(r"^\W*(?:please\s+)?(?:do not|don'?t|never|we won'?t|won'?t|let'?s not|we should not|we "
                            r"shouldn'?t)\s+(?:\w+\s+){0,2}?(?:switch|move|change|migrate|replace|swap|revert|go back)\b",
                            re.I)
# Reported speech: a quotation introduced by saying, writing or proposing ('the draft said "use B"').
REPORTED = re.compile(r"\b(?:said|says|wrote|writes|suggested|suggests|proposed|proposes|claimed|claims|read|reads|"
                      r"stated|states|according to)\b[^\"“”]{0,40}[\"“]", re.I)
NEGATION = re.compile(r"\b(don'?t|do not|never|stop|avoid|no longer|not|won'?t|without)\b", _I)
NEGATE_REPLY = re.compile(r"^\s*(?:no|nope|don'?t|do not|not that|cancel|stop|nej)\b", _I)
PROPOSAL = re.compile(
    r"\b(i (?:suggest|recommend|propose|would|could|can|'d)|we could|you could|you might|consider|"
    r"how about|shall i|should i|shall we|should we|do you want me to|want me to|i'?ll|i will|next,? i|my plan|"
    r"the plan is|"
    r"option [a-d1-4]|recommend(?:ed|ation)?)\b", _I)
ASSISTANT_DONE = re.compile(r"\b(i(?:'ve| have) (?:fixed|implemented|added|updated|removed|changed|created|written|"
                            r"refactored|deployed|committed|finished|completed)|is now (?:fixed|working|done)|"
                            r"all tests pass(?:ed)?|tests pass(?:ed)?)\b", _I)
TOOL_SIGNAL = re.compile(r"(\b\d+ (?:passed|failed|errors?|warnings?|skipped)\b|\bFAILED\b|\bERROR\b|Traceback|"
                         r"\bexit (?:code|status)[ :]+\d+|\berror(?:\[E\d+\])?:|\bpanicked\b|BUILD (?:SUCCESSFUL|FAILED))")

SLOT_PATTERNS = (
    # Explicit standing: "treat X as current (and Y as superseded)", "treat Y as superseded", "X supersedes Y".
    ("vr", _Lazy(r"^(?:.*?\b)?treat\s+(?P<value>.{1,80}?)\s+as\s+(?:current|authoritative|the (?:decision|plan|"
                      r"current \w+))(?:,?\s+and\s+(?:both\s+)?(?P<rejected>.{1,120}?)\s+as\s+(?:superseded|outdated|"
                      r"obsolete|stale|historical|replaced))?\b.*$", _I)),
    ("r", _Lazy(r"^(?:.*?\b)?treat\s+(?:both\s+)?(?P<rejected>.{1,120}?)\s+as\s+(?:superseded|outdated|obsolete|"
                     r"stale|historical|replaced)\b.*$", _I)),
    ("vr", _Lazy(r"^(?:.*?\b)?(?P<value>[\w`'./ -]{2,60}?)\s+(?:replaces|supersedes)\s+(?P<rejected>.{1,80}?)"
                      r"\s*[.!]?$", _I)),
    # A claim declared wrong is rejected as a whole: "the 18 percent figure was wrong", "the earlier claim is
    # contradicted by the new estimate". ("I was wrong" names no claim and is dropped as a pronoun.)
    ("r", _Lazy(r"^(?:.*?,\s+)?(?P<rejected>[\w`'.%/ -]{2,80}?)\s+(?:is|was|are|were|turned out to be)\s+"
                     r"(?:(?:clearly|actually|simply|just|now)\s+)?(?:wrong|incorrect|mistaken|inaccurate|false|"
                     r"overstated|unreliable|not (?:true|right|correct|accurate|reliable)|contradicted\b.*)\s*(?:[,.;!]|$)",
                     _I)),
    ("r", _Lazy(r"^(?:.*?\b)?(?P<rejected>[\w`'./ -]{2,60}?)\s+(?:is|was|are|were)\s+(?:now\s+)?(?:ruled out|"
                     r"rejected|dropped|a dead end|not an option|superseded|outdated|obsolete|deprecated|"
                     r"no longer (?:current|valid|used|the plan|an option))\b", _I)),
    ("r", _Lazy(r"^(?:.*?\b)?(?P<rejected>[\w`'./ -]{2,60}?)\s+(?:is|are)\s+(?:now\s+)?off the table\b", _I)),
    ("r", _Lazy(r"^(?:.*?\b)?(?:we|i)?\s*(?:have\s+|'ve\s+)?decided against\s+(?P<rejected>.{2,80}?)\s*[.!]?$", _I)),
    ("r", _Lazy(r"^(?:(?:ok(?:ay)?|so|and|then|please|also),?\s+)?(?:forget(?: about)?|drop|ditch|scrap|cancel|nix|"
                     r"abandon|get rid of)\s+(?P<rejected>.{2,80}?)\s*[.!]?$", _I)),
    ("r", _Lazy(r"^(?:.*?\b)?no more\s+(?P<rejected>.{2,60}?)\s*[.!]?$", _I)),
    ("r", _Lazy(r"^(?:we|i|they|he|she|[A-ZÅÄÖ][\w'-]+)\s+(?:have\s+|has\s+|'ve\s+)?(?:quit|quits|stopped|dropped|"
                     r"ditched|scrapped|abandoned|gave up(?: on)?|gives up(?: on)?)\s+(?P<rejected>[^,;]{2,60}?)\s*[.!]?$", re.I)),
    ("r", _Lazy(r"^(?:the\s+|our\s+|my\s+)?(?P<rejected>[\w' -]{2,60}?)\s+(?:fell through|was called off|got called off|"
                     r"was cancell?ed|got cancell?ed|is off)\s*[.!]?$", _I)),
    ("vsr", _Lazy(r"^(?:.*?\b)?(?P<value>[\w' -]{2,40}?)\s+(?:has\s+|have\s+)?(?:took|takes|taking|taken|will take)\s+"
                       r"over\s+(?:the\s+)?(?P<subject>.{2,60}?)\s+from\s+(?P<rejected>[\w' -]{2,40}?)\s*[.!]?$", _I)),
    # value + rejected: "use B instead of A", "B, not A", "not A but B", "switch from A to B", "replace A with B",
    # "rename A to B"
    ("rv", _Lazy(r"^(?:.*?\b)?(?:switch(?:ed|ing)?|mov(?:e|ed|ing)|migrat(?:e|ed|ing)|chang(?:e|ed|ing))\s+"
                      r"(?:[\w'-]+\s+){0,4}?from\s+(?P<rejected>.{1,80}?)\s+(?:to|over to)\s+(?P<value>.{1,80}?)\s*[.!]?$",
                      _I)),
    ("rv", _Lazy(r"^(?:.*?\b)?replace[sd]?\s+(?P<rejected>.{1,80}?)\s+with\s+(?P<value>.{1,80}?)\s*[.!]?$", _I)),
    ("rv", _Lazy(r"^(?:.*?\b)?renam(?:e|ed|es|ing)\s+(?P<rejected>.{1,60}?)\s+(?:to|as)\s+(?P<value>.{1,60}?)\s*[.!]?$",
                      _I)),
    ("rv", _Lazy(r"^(?:.*?\b)?not\s+(?P<rejected>.{1,80}?),?\s+but\s+(?P<value>.{1,80}?)\s*[.!]?$", _I)),
    ("vr", _Lazy(r"^(?:(?:actually|ok(?:ay)?|so|no),?\s+)?(?:let'?s\s+|we(?:'ll| will| should)?\s+|please\s+)?"
                      r"(?:use|go with|pick|choose|keep|adopt|prefer|try|take|deploy (?:to|on)|target|run)\s+"
                      r"(?P<value>.{1,80}?),?\s+(?:instead of|rather than|not|over)\s+(?P<rejected>.{1,80}?)\s*[.!]?$", _I)),
    ("vr", _Lazy(r"^(?:(?:actually|ok(?:ay)?|so|no),?\s+)?(?P<value>.{1,80}?)(?:,\s*not\s+|\s+instead of\s+|"
                      r"\s+rather than\s+)(?P<rejected>.{1,80}?)\s*[.!]?$", _I)),
    ("sv", _Lazy(r"^(?:.*?\b)?(?:use|go with|pick|choose|adopt|switch to|move to|go back to|switch back to|"
                      r"return to|revert to)\s+(?P<value>.{1,60}?)\s+(?:for|as)\s+(?:the\s+)?(?P<subject>.{1,60}?)\s*[.!]?$",
                      _I)),
    # A value changed: "raise the minimum password length to 12", "pushed the deadline back to May 4", "set X to Y".
    ("sv", _Lazy(r"^(?:.*?\b)?(?:rais(?:e|ed|es|ing)|lower(?:ed|s|ing)?|increas(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|"
                      r"reduc(?:e|ed|es|ing)|bump(?:ed|s|ing)?|upp(?:ed|ing)|extend(?:ed|s|ing)?|shorten(?:ed|s|ing)?|"
                      r"cut|chang(?:e|ed|es|ing)|set|updat(?:e|ed|es|ing)|mov(?:e|ed|es|ing)|push(?:ed|es|ing)?|"
                      r"turn(?:ed|s|ing)?|"
                      r"reschedul(?:e|ed|es|ing)|postpon(?:e|ed|es|ing)|delay(?:ed|s|ing)?|make|made)\s+"
                      r"(?:the\s+|our\s+|my\s+|your\s+)?(?P<subject>[\w' -]{2,50}?)\s+(?:back\s+|forward\s+|up\s+|down\s+)?"
                      r"(?:to|until)\s+(?P<value>.{1,60}?)\s*[.!]?$", _I)),
    ("sv", _Lazy(r"^(?:.*?\b)?(?:the\s+|our\s+|my\s+)?(?P<subject>[\w' -]{2,50}?)\s+(?:got\s+|has been\s+|was\s+|were\s+|"
                      r"is\s+|are\s+)?(?:moved|pushed(?: back)?|postponed|rescheduled|delayed|raised|lowered|increased|"
                      r"decreased|reduced|bumped|upped|extended|shortened|changed|renamed|switched|brought forward)\s+"
                      r"(?:back\s+)?(?:to|until)\s+(?P<value>.{1,60}?)\s*[.!]?$", _I)),
    # Where something lives or runs: "our CI runs on Python 3.11", "deploy the docs site to GitHub Pages".
    ("sv", _Lazy(r"^(?:.*?\b)?deploy(?:ed|s|ing)?\s+(?:the\s+|our\s+)?(?P<subject>[\w' -]{2,50}?)\s+(?:to|on)\s+"
                      r"(?P<value>.{1,60}?)\s*[.!]?$", _I)),
    ("sv", _Lazy(r"^(?:.*?\b)?(?:the\s+|our\s+|my\s+)?(?P<subject>[\w' -]{2,50}?)\s+(?:now\s+)?(?:runs?|lives?|is hosted|"
                      r"are hosted|is stored|are stored|is kept|are kept|deploys?|is deployed|are deployed|sits?)\s+"
                      r"(?:now\s+)?(?:on|in|at|to)\s+(?P<value>.{1,60}?)\s*[.!]?$", _I)),
    ("sv", _Lazy(r"^(?:.*?\b)?(?:my|our|the|your|his|her|their)\s+(?P<subject>[\w'-]{2,30}(?:\s+[\w'-]{2,30}){0,2})"
                      r"\s*:\s+(?P<value>\S.{0,79}?)\s*[.!]?$", _I)),
    ("sv", _Lazy(r"^(?:.*?\b)?(?i:a|an|my|our|the|their|his|her)\s+(?i:new)\s+(?P<subject>[\w'-]{2,30}(?:\s+[\w'-]{2,30})?)"
                      r"\s*[,:]\s+(?P<value>[A-ZÅÄÖÉÜ].{0,79}?)\s*[.!]?$")),
    ("sv", _Lazy(r"^(?:actually,?\s+|correction:?\s+|update:?\s+|note:?\s+)?(?:the\s+|our\s+|my\s+)?"
                      r"(?P<subject>[\w' -]{2,50}?)\s+(?:should be|must be|will be|is going to be|is now|is still|"
                      r"is|are|=|:)\s+(?P<value>.{1,80}?)\s*[.!]?$", _I)),
    ("r", _Lazy(r"^(?:.*?\b)?(?:don'?t|do not|never|stop|avoid|no longer|won'?t)\s+(?:use|using|run|running|"
                     r"try|trying|do|doing)?\s*(?:the\s+)?(?P<rejected>.{2,80}?)\s*(?:anymore|any more)?\s*[.!]?$", _I)),
)
# Where a slot value stops: a stated reason or condition is not part of the thing chosen or rejected
# ("R2, not S3, because data residency requires it" rejects "S3").
_SLOT_TAIL = _Lazy(r",?\s+(?:because|since|due to|so that|unless|until|given that|as long as|which|while)\b.*$|"
                        r"\s+after\s+(?:the|a|an|our|my|last|that|this|those|these)\b.*$|"
                        r",\s+(?:as|so|but|and then)\b.*$|,\s+(?:we|i|you|they|it|my|our|the|let'?s)\b.*$|"
                        r"\s+and\s+(?:use|go|switch|move|put|keep|start|try)\b.*$", _I)
_VALUE_TAIL = _Lazy(r",\s+(?:[A-ZÅÄÖ][\w.-]*\s+[\w'-]+|(?i:the|we|i|it|they|my|our|their|this|that|but|so|because|"
                         r"which|who|let'?s)\b).*$")
_LIST_SPLIT = _Lazy(r"\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+", _I)
VALUE_SEP = " | "
_SUBJECT_STOP = frozenset({"it", "this", "that", "there", "here", "which", "what", "who", "i", "we", "you", "they",
                           "us", "me", "them", "him", "her",
                           "do", "does", "did", "is", "are", "was", "were", "should", "must", "can", "will", "would",
                           "could", "may", "might", "please", "just", "so", "and", "but", "or"})
GENERIC = frozenset({"old", "new", "previous", "earlier", "current", "idea", "approach", "workaround", "solution",
                     "way", "method", "option", "plan", "thing", "stuff", "version", "one", "setup", "fix", "first",
                     "second", "last", "other", "same", "use", "using", "used", "instead"})
_LEAD = re.compile(r"^(?:(?:we|i|you|they)\s+)?(?:may(?!\s+\d)|might|could|should|would|will|must|can)?\s*(?:need to|have to|"
                   r"want to|try to)?\s*(?:need|use|try|go with|adopt|have|get|switch to|move to)?\s*", re.I)
ISSUE = re.compile(r"\b(bug|still fails?|failing|fails|broken|crash(?:es|ed)?|regression|doesn'?t work|does not work|"
                   r"not working|issue|problem|error|obstacle|still (?:recurring|unstable|active|there|slow|wrong)|"
                   r"recurring|unstable|weakness|struggl\w*|confused|mistake|keeps? (?:failing|breaking|happening)|"
                   r"not (?:fully )?(?:stable|resolved|fixed)|slowdown|blocked|blocker)\b", re.I)
_THIRD_PERSON = (r"keeps|runs|leaves|starts|ends|takes|costs|uses|needs|stays|lasts|arrives|departs|opens|closes|"
                 r"holds|includes|covers|sends|ships|pays|gets|requires|contains|supports|expires|renews|meets|"
                 r"returns|happens|goes|comes|lives|works|charges")
_IMPERATIVE = (r"(?:use|drop|switch|move|stop|keep|go|put|add|remove|set|make|book|cancel|ask|send|run|deploy|plan|"
               r"pay|start|try|update|delete|rename|pick|choose|skip|ditch|scrap|forget|avoid|replace|install)")
# Clause boundaries inside one sentence: "...; ...", "..., and the ...", "X, so drop A and use B", comma splices
# ("The V60 is off the table, we're leasing ..."), and coordinated predicates ("runs at 02:00 and keeps 14 days").
_CLAUSE = _Lazy(
    r";\s+|,\s+and\s+(?=(?:the|any|we|i|our|my|you)\b)|,\s+(?:so|then|and then)\s+"
    rf"|,\s+(?=(?:(?:we|i|you|they)(?:'re|'ll|'ve|'m|'d)?\s|let'?s\s|{_IMPERATIVE}\b))"
    rf"|\s+and\s+(?={_IMPERATIVE}\b)"
    rf"|\s+and\s+(?=(?:{_THIRD_PERSON})\b)"
    r"|,\s+(?=(?:it|he|she|that|this|there)(?:'s|’s|\s+(?:is|was|does|did|has|will|runs|lives|goes|comes|starts)\b))"
    r"|,\s+(?=(?:our|my|the|their|his|her|your)\s+(?:new\s+)?[\w-]+\s+(?:is|are|was|were|will|has|have|lives?|"
    r"runs?|goes?|comes?|starts?)\b)"
    r"|,\s+(?=[\w-]+\s+(?:live|lives|run|runs|go|goes|is|are|was|were|isn'?t|doesn'?t|don'?t)\b)", re.I)
_AND = _Lazy(r"^\s+and\s+$", re.I)
_IMPERATIVE_START = _Lazy(_IMPERATIVE + r"\b", re.I)  # "drop pnpm and use bun": two words are a clause here
OPEN_QUESTION = re.compile(
    r"^(?:should|shall|could|would|do we need|does it need|is it (?:worth|better|ok|okay|safe)|are we sure|what about|"
    r"how (?:should|do|can|could|would) (?:we|i) (?:handle|approach|deal|fix|solve|structure|design|support|test|"
    r"deploy|migrate)|which (?:option|approach|one|library|database|provider|model|plan) should|any (?:ideas|thoughts)|"
    r"what(?:'s| is) the (?:best|right) way|ska vi|borde vi|vad gör vi med)\b|\b(?:still (?:open|unresolved|unclear)|"
    r"undecided|not sure (?:yet|whether|if))\b", re.I)
WEAK_CORRECTION = re.compile(r"\b(instead of|instead|rather than|not .{1,60}?,? but)\b", re.I)
STRONG_CORRECTION = re.compile(
    r"\b(actually|correction|scratch that|change of plans?|i was wrong|wrong|incorrect|outdated|on second thought|"
    r"changed? (?:my|our) minds?|we changed|forget (?:what i said|that|the)|replace[sd]?|switch(?:ed|ing)?|"
    r"mov(?:e|ed|ing) to|migrat\w+|update:|revised?:|contradict\w*|turned out|no longer|superseded|unreliable|"
    r"not reliable|overstated|egentligen|ändra)\b", re.I)
MODAL = re.compile(r"\b(should|let'?s|we'?ll|we will|must|need to|have to|going to|please|from now on|use|go with)\b",
                   re.I)
# A person saying what should be done is deciding ("We should use asyncio for the scheduler"), unlike a
# question ("Should we...?"), a todo ("we should also...") or a hedge ("we should probably think about...").
MODAL_DECISION = re.compile(
    r"^(?:(?:ok(?:ay)?|so|then|actually|i think|i guess|in the end|for now),?\s+)*(?:we|you|i)(?:'d| would)?\s+"
    r"(?:should|ought to|had better|'d better|are going to|will|'ll)\s+(?!also\b|probably\b|maybe\b|perhaps\b|"
    r"think\b|consider\b|discuss\b|talk\b|look into\b|check whether\b)\w+", re.I)
# "Customers ask whether the retries are fixed" reports a question, not a completion.
DONE_HEDGE = re.compile(r"\b(?:whether|if|once|until|when|asking|ask|asked|wondering|hope)\b[^.!?]{0,60}?\b(?:done|fixed|"
                        r"completed?|finished|resolved|merged|shipped|deployed|solved|works|working|passes|stable)\b", re.I)
# Words that put an option on the losing side: mentioning one of these next to an option does not affirm it.
AGAINST = re.compile(r"\b(superseded|outdated|obsolete|stale|deprecated|ruled out|reject(?:ed)?|no longer|don'?t|"
                     r"do not|never|avoid|instead of|rather than|replace[sd]?|drop(?:ped)?|not)\b", re.I)
REQUEST = re.compile(r"^(?:(?:actually|ok(?:ay)?|so|hey),?\s+)?(?:can|could|would|will) you\b|^please\b", re.I)
WH_START = re.compile(r"^(?:what|how|why|when|where|which|who|whom|whose|vad|hur|varför|när|vilken)\b", re.I)

# ---------------------------------------------------------------------------------- changes in ordinary wording
# How people say that something changed, beyond the explicit correction markers above: a value moved, was raised
# or renamed, a role was handed over, a choice was reversed, or something holds "now" or "from now on". A change
# can replace an earlier item about the same thing (see ``_resolve``); a hedge ("might", "if", "not confirmed")
# keeps it from replacing anything, and an addition ("also", "too") never replaces.
CHANGE_TO = _Lazy(
    r"\b(?:mov(?:e|ed|es|ing)|push(?:ed|es|ing)?|postpon(?:e|ed|es|ing)|reschedul(?:e|ed|es|ing)|delay(?:ed|s|ing)?|"
    r"(?:brought|bring|brings|bringing) forward|rais(?:e|ed|es|ing)|lower(?:ed|s|ing)?|increas(?:e|ed|es|ing)|"
    r"decreas(?:e|ed|es|ing)|reduc(?:e|ed|es|ing)|bump(?:ed|s|ing)?|upp(?:ed|ing)|upgrad(?:e|ed|es|ing)|"
    r"downgrad(?:e|ed|es|ing)|chang(?:e|ed|es|ing)|switch(?:ed|es|ing)?|renam(?:e|ed|es|ing)|extend(?:ed|s|ing)?|"
    r"shorten(?:ed|s|ing)?|cut|cuts|cutting|updat(?:e|ed|es|ing)|swap(?:ped|s|ping)?|migrat(?:e|ed|es|ing)|"
    r"transfer(?:red|s|ring)?|reassign(?:ed|s|ing)?|went (?:up|down)|go(?:es)? (?:up|down)|(?:is|are|was|were) "
    r"(?:up|down)|capped|turn(?:ed|s|ing)?|hand(?:ed|s|ing)?|pass(?:ed|es|ing)?)\b(?:\s+[\w'.,-]+){0,5}?\s+"
    r"(?:to|until|till|back to|over to|off|away from)\s+\S|"
    r"\bput(?:s|ting)?\b(?:\s+[\w'.,-]+){0,4}?\s+(?:up|down)\b|"
    r"\bchang(?:ed|es|ing)\s+(?:our|my|the|his|her|their|your)\s+[\w-]+", re.I)
TAKEOVER = _Lazy(r"\b(?:took|takes|taking|has taken|have taken|will take) over\b|\bnow (?:owns|runs|leads|handles)\b|"
                      r"\b(?:is|are) now (?:owned|run|led|handled|done) by\b|\bhanded (?:\w+ )?over to\b|"
                      r"\b(?:replaced|succeeded) by\b", re.I)
_LASTING = (r"from now on|these days|nowadays|any ?more|no longer|going forward|from today|"
            r"from (?:next|this) \w+|from (?:mon|tues|wednes|thurs|fri|satur|sun)day|"
            r"from (?:january|february|march|april|may|june|july|august|september|october|november|december)|"
            r"as of (?:today|now|this|next|\w+day|\d)|starting (?:today|tomorrow|this|next|on|from|\w+day)|"
            r"effective (?:immediately|today|now|from)|since the (?:upgrade|update|change|migration|move)|"
            r"(?:my|our|the|your) new")
TEMPORAL = _Lazy(r"\b(?:now|" + _LASTING + r")\b", re.I)
# Wording that says a change lasts ("from now on", "these days", "my new ..."), unlike a bare "now", which also
# describes how things stand ("the tests take 40 seconds now").
LASTING = _Lazy(r"\b(?:" + _LASTING + r")\b", re.I)
# "Still" says something holds as before ("pick-up is still at 18:30"): never a change by itself.
STILL = _Lazy(r"\bstill\b", re.I)
# An estimate or expectation ("we're expecting 120 guests", "about 40"): a later stated value of the same thing
# replaces it without any change wording.
ESTIMATE = _Lazy(r"\b(?:(?:expect(?:s|ed|ing)?|anticipat(?:e|es|ed|ing)|plan(?:s|ned|ning)? for)\s+(?:about\s+|around\s+|"
                 r"roughly\s+|maybe\s+|some\s+|up to\s+|at least\s+)?\d|estimat(?:e|es|ed|ing)|projected|forecast(?:s|ed)?|"
                 r"(?:about|around|roughly|approximately|approx\.?|circa|ca\.)\s+\d|\d[\d,.]*\s*(?:or so|-?ish)\b)", re.I)
REVERSAL = _Lazy(r"\b(?:after all|go(?:ing)? back to|went back to|back to|revert(?:ed|ing)? (?:back )?to|"
                      r"return(?:ed|ing)? to|changed? (?:my|our) minds?|reinstate[sd]?)\b", re.I)
# A correction that points at what was just said, with or without repeating its words.
DISCOURSE = _Lazy(r"^\W*(?:actually|scratch that|on second thought|on reflection|sorry,? i meant|i meant|"
                       r"sorry,? wrong|my mistake|"
                       r"no,? wait|wait,|correction|never ?mind|let me correct (?:that|myself)|i misspoke)\b", re.I)
ADDITIVE = _Lazy(r"\b(?:also|as well|in addition|additionally|besides|on top of that|add(?:ed|ing|s)? (?:a|an|"
                      r"another|one more))\b|\btoo\b(?=\s*(?:[.!?,;]|$))", re.I)
HEDGE = _Lazy(r"\b(?:might|maybe|perhaps|possibly|probably|could|considering|thinking (?:about|of)|"
                   r"there'?s a (?:chance|possibility)|chances? (?:that|of)|tbd|to be (?:decided|confirmed|announced)|"
                   r"nothing (?:is |has been )?(?:booked|set|fixed|settled|signed)(?: yet)?|"
                   r"not (?:yet )?(?:booked|settled|signed)|pending (?:approval|confirmation|sign-?off)|"
                   r"not (?:yet )?(?:confirmed|decided|sure|final|official)|nothing (?:is |has been )?(?:confirmed|"
                   r"final|decided)(?: yet)?|tentative(?:ly)?|unconfirmed|if|whether|wondering|asking)\b|"
                   r"\bwould\b(?!\s+(?:rather|like|prefer))", re.I)
HEDGE_MAY = _Lazy(r"(?<![A-Za-z])may(?![A-Za-z])")  # lower-case "may" hedges; "May 4" is a date
# Words that judge something as wrong or poor. They are among the correction cues above because a claim judged
# wrong is withdrawn ("the 18 percent figure was wrong"); by themselves they change no choice (see ``Item.judgement``).
JUDGEMENT = _Lazy(
    r"\b(?:(?:was|is|were|are|turned out to be) (?:(?:clearly|actually|simply|just|now) )?(?:wrong|incorrect|outdated|"
    r"mistaken|a mistake|inaccurate|false|not (?:true|right|correct|accurate|reliable)|no longer (?:reliable|accurate|"
    r"valid|correct|true|supported|right))|that'?s (?:wrong|incorrect|not right|outdated)|i was wrong|contradict(?:s|ed)?|"
    r"turned out|unreliable|overstated|does(?:n'?t| not) hold(?: up)?|not (?:a )?(?:reliable|valid) (?:estimate|number|"
    r"figure|result))\b", re.I)
# What someone would like is not how things stand ("Some of the team would prefer lunch at 12:30").
WISH = _Lazy(r"\b(?:(?:would|'d)\s+(?:prefer|like|love|rather)|wish(?:es|ed)?|hop(?:e|es|ed|ing)|prefers?|"
             r"wants?(?:\s+to)?|wanted|asked for|is asking for|are asking for)\b", re.I)
# Where a stated reason begins: what follows is not what the sentence asserts ("... now that the roof needs fixing
# too" adds nothing to the budget it caps).
REASON_CLAUSE = _Lazy(r",?\s+(?:because|since|now that|so that|given that|although|even though|though)\b.*$", re.I)

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_MONTH_NUMBER = {m: i for i, names in enumerate((("jan", "january"), ("feb", "february"), ("mar", "march"),
                                                ("apr", "april"), ("may",), ("jun", "june"), ("jul", "july"),
                                                ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"),
                                                ("nov", "november"), ("dec", "december")), 1) for m in names}
_UNIT = {"%": "%", "percent": "%", "per cent": "%", "mg": "mg", "mcg": "mcg", "g": "g", "kg": "kg", "ml": "ml",
         "l": "l", "km": "km", "mi": "mi", "m": "m", "cm": "cm", "mm": "mm", "gb": "gb", "mb": "mb", "tb": "tb",
         "kb": "kb", "day": "day", "days": "day", "week": "week", "weeks": "week", "month": "month", "months": "month",
         "year": "year", "years": "year", "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
         "minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute", "second": "second",
         "seconds": "second", "sec": "second", "secs": "second", "character": "character", "characters": "character",
         "char": "character", "chars": "character", "item": "item", "items": "item", "tablet": "tablet",
         "tablets": "tablet", "pill": "tablet", "pills": "tablet", "times": "times", "step": "step", "steps": "step",
         "page": "page", "pages": "page", "word": "word", "words": "word", "room": "room", "rooms": "room",
         "seat": "seat", "seats": "seat", "attempt": "attempt", "attempts": "attempt"}
for _w in ("people", "person", "persons", "guest", "guests", "attendee", "attendees", "participant", "participants",
           "user", "users", "engineer", "engineers", "member", "members", "employee", "employees", "kid", "kids",
           "child", "children"):
    _UNIT[_w] = "people"
_UNIT_RE = "|".join(sorted((re.escape(u) for u in _UNIT), key=len, reverse=True))
UNIT_WORDS = frozenset(stem(u) for u in _UNIT if u.isalpha() and u not in ("room", "rooms", "seat", "seats", "page",
                                                                             "pages", "step", "steps", "item", "items"))
# The name of a currency belongs to an amount as a unit does to a quantity: two lines that both give a price in
# kronor share nothing of what they are about.
UNIT_WORDS |= frozenset(stem(w) for w in ("kr", "kronor", "krona", "sek", "nok", "dkk", "usd", "eur", "gbp", "dollar",
                                          "dollars", "euro", "euros", "pound", "pounds"))
_WORD_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                 "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                 "hundred": 100, "dozen": 12}
_NUM = r"(?:\d[\d,]*(?:\.\d+)?|(?:" + "|".join(_WORD_NUMBERS) + r")(?=\s))"
# (kind, pattern) in priority order; a span taken by an earlier kind is not read again.
VALUE_PATTERNS = (
    ("date", _Lazy(rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b(?P<m1>{_MONTH})\.?\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b|"
                        rf"\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>{_MONTH})\b|"
                        rf"\bthe\s+(?P<d3>\d{{1,2}})(?:st|nd|rd|th)\b", re.I)),
    ("version", _Lazy(r"\b(?:python|node(?:\.?js)?|postgres(?:ql)?|mysql|java|ruby|go|php|rust|perl|ios|android|"
                           r"macos|ubuntu|debian|version|release|v)\s?v?(?P<v>\d+(?:\.\d+)*)\b|\b(?P<s>\d+\.\d+\.\d+)\b",
                           re.I)),
    ("time", _Lazy(r"\b(?P<h>[01]?\d|2[0-3]):(?P<mi>[0-5]\d)\b|\b(?P<h2>1[0-2]|0?[1-9])(?::(?P<mi2>[0-5]\d))?\s?"
                        r"(?P<ap>am|pm)\b|\b(?:at|by|from|until|till|to)\s+(?P<h3>[01]?\d|2[0-3])\.(?P<mi3>[0-5]\d)\b|"
                        r"\b(?P<named>midnight|noon|midday)\b", re.I)),
    ("weekday", _Lazy(r"\b(?P<w>mon|tues|wednes|thurs|fri|satur|sun)days?\b|\b(?P<w2>weekday|weekend)s?\b", re.I)),
    ("money", _Lazy(rf"[$€£]\s?(?P<n>{_NUM})\s?k?\b|\b(?P<n2>{_NUM})\s?k?\s?(?:kr|kronor|sek|nok|dkk|usd|eur|gbp|"
                         rf"dollars?|euros?|pounds?)\b", re.I)),
    ("quantity", _Lazy(rf"\b(?P<n>{_NUM})\s?(?P<u>{_UNIT_RE})(?![\w])", re.I)),
    ("number", _Lazy(r"(?<![\w.,:/$€£-])(?P<n>\d[\d,]*(?:\.\d+)?)(?![\w:/%])|\b(?P<w>"
                          + "|".join(_WORD_NUMBERS) + r")\s+(?=[a-z])", re.I)),
)


def _number(text: str) -> str:
    if text.casefold() in _WORD_NUMBERS:
        return str(_WORD_NUMBERS[text.casefold()])
    value = text.replace(",", "")
    try:
        return repr(float(value)).removesuffix(".0")
    except ValueError:
        return value


@memo(maxsize=8192)
def typed_values(text: str) -> tuple[tuple[str, str], ...]:
    """The typed values a sentence states (kind, normal form): dates, versions, times, weekdays, money, quantities
    with their unit and plain numbers, each read once in that order of priority."""
    taken: list[tuple[int, int]] = []
    out: list[tuple[str, str]] = []
    for kind, pattern in VALUE_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < e and s < end for s, e in taken):
                continue
            g = match.groupdict()
            if kind == "date":
                if g.get("m1") or g.get("m2"):
                    month = _MONTH_NUMBER.get((g.get("m1") or g.get("m2") or "").casefold().rstrip("."), 0)
                    value = f"{month:02d}-{int(g.get('d1') or g.get('d2')):02d}"
                elif g.get("d3"):
                    value = f"d{int(g['d3']):02d}"
                else:
                    value = match.group(0)
            elif kind == "version":
                value = g.get("v") or g.get("s") or match.group(0)
            elif kind == "time" and g.get("named"):
                value = "00:00" if g["named"].casefold() == "midnight" else "12:00"
            elif kind == "time":
                hour, minute = g.get("h") or g.get("h2") or g.get("h3"), g.get("mi") or g.get("mi2") or g.get("mi3")
                h = int(hour)
                if g.get("ap"):
                    h = h % 12 + (12 if g["ap"].casefold() == "pm" else 0)
                value = f"{h:02d}:{int(minute or 0):02d}"
            elif kind == "weekday":
                value = (g.get("w") or g.get("w2") or "").casefold()
            elif kind == "money":
                value = _number(g.get("n") or g.get("n2") or "")
            elif kind == "quantity":
                value = f"{_UNIT.get(g['u'].casefold(), g['u'].casefold())}:{_number(g['n'])}"
            else:
                value = _number(g.get("n") or g.get("w") or "")
            taken.append((start, end))
            out.append((kind, value))
    return tuple(out)


def _numeric(kind: str, value: str) -> str | None:
    if kind in ("number", "money"):
        return value
    if kind == "quantity":
        return value.split(":", 1)[1]
    return None


def value_conflict(new: str, old: str) -> bool:
    """Does ``new`` state a value of a kind ``old`` also states, different from every value of that kind there?

    A new plain number can stand for an amount or a quantity ("raise it to 12" against "at least 8 characters");
    a quantity compares only within its unit ("30 days" against "14 days", not "2 people" or a bare "502")."""
    new_values, old_values = typed_values(new), typed_values(old)
    if not new_values or not old_values:
        return False
    for kind, value in new_values:
        if kind == "quantity":
            # A value with a unit compares only with the same unit: "300 seconds" says nothing about "502 responses".
            unit = value.split(":", 1)[0]
            same = [v for k, v in old_values if k == "quantity" and v.split(":", 1)[0] == unit]
        elif kind == "number":
            same = [_numeric(k, v) for k, v in old_values if k in ("number", "money", "quantity")]
            same = [v for v in same if v is not None]
            if same and value not in same:
                return True
            continue
        elif kind == "money":
            same = [_numeric(k, v) for k, v in old_values if k in ("money", "number")]
        else:
            same = [v for k, v in old_values if k == kind]
        if same and value not in same:
            return True
    return False


PARTLY = "partly changed"  # the reason of an item that a later one changed in part: it stays in force, pointing on
# The reason of an item that a later line of the person's may have changed: the later line says something is new
# about the same thing ("now") in the place where this one gives a value, and nothing in the words says that this
# one ended. It stays in force, pointing on; every surface shows both lines and says so.
UNSURE = "possibly changed"
_NUMERIC_KINDS = frozenset({"number", "money", "quantity"})


def leaves_values(new: str, old: str) -> bool:
    """Does ``old`` state a value of a kind ``new`` gives none of ("Mondays at 11:00" when only the day moved, the
    Saturday hours when only the weekday closing changed)? What the change does not speak of still holds. A
    version number belongs to the thing it versions ("MySQL 8") and is not a value of its own here."""
    new_kinds = {kind for kind, _ in typed_values(new)}
    new_pairs = set(typed_values(new))
    # Numbers of different things: "16 CPU cores" says nothing about "32 GB of RAM". When every number in the change
    # says what it counts, an earlier number that counts something else still holds; a bare number ("raise it to
    # 12") may stand for any of them, unless its sentence names one of the things counted.
    spoken = spoken_counts(new, old)
    if spoken and any(things not in spoken for things in _counted(old)):
        return True
    for kind, value in typed_values(old):
        if kind == "version":
            continue
        if kind in new_kinds:
            # The same kind of day, but the change names one of the earlier days again and is silent on this one
            # ("... on weekdays" where the earlier line also gave the Saturday hours): it speaks of that part only.
            if kind in ("weekday", "date") and (kind, value) not in new_pairs and any(
                    k == kind and (k, v) in new_pairs for k, v in typed_values(old)):
                return True
            continue
        if kind in _NUMERIC_KINDS and new_kinds & _NUMERIC_KINDS:
            continue
        return True
    if new_pairs and not (_untyped_names(new) - _values_named(old) - _subject_names(new)):
        said = {fold(t) for t in terms(strip_speaker(new))}
        if any(name not in said for name in _untyped_names(old) - _subject_names(old)):
            return True
    return False


def spoken_counts(new: str, old: str) -> tuple[frozenset[str], ...]:
    """Which of the things an earlier line counts a change speaks of: those whose every word the change's sentence
    names ("a 20 second read timeout" speaks of the read timeout, not of "a 30 second write timeout"; "the staff
    count is now 15" of the staff, not of the floors). Empty when the change gives no number, when the earlier
    line has a number that does not say what it counts (a street number, a postal code), or when the sentence
    names none of them ("raise it to 12"): then its number may stand for any."""
    counted, earlier = _counted(new), _counted(old)
    if not counted or not earlier or not all(earlier):
        return ()
    words = {stem(fold(t)) for t in terms(strip_speaker(new))} | set().union(*counted)
    return tuple(things for things in earlier if all(any(related(a, w) for w in words) for a in things))


_CHOICE_ASKED = _Lazy(r"(?:\b(by|before|until|till|after|since)\s+(?:(?:the|next|this)\s+)*)?([^\W_]+)\s+or\s+"
                      r"(?:(?:on|at|in|to|with|by|for|before|after|the|a|an)\s+)*([^\W_]+)", re.I)


_DEADLINE = _Lazy(r"\b(?:by|before|until|till|no later than|after|since)\s+(?:(?:the|next|this|end of)\s+)*[^\W_]+", re.I)


def _answers_choice(answer: str, question: str) -> bool:
    """A question that offers alternatives ("... on Monday or Friday?") is answered by a line that names one of
    them or gives another value of their kind ("on Wednesday"), not by any line about the same thing ("the start
    date must be in the calendar"). A question that offers none is left to the shared words."""
    asked = _CHOICE_ASKED.search(strip_speaker(question))
    if asked is None or fold(asked.group(3)) in ("not", "no"):
        return True
    alternatives = {stem(fold(asked.group(2))), stem(fold(asked.group(3)))}
    # Not as a limit set for something else ("... must be in the calendar by Friday" names Friday as a deadline),
    # unless a limit is what was asked for ("deliver by Monday or Friday?").
    body = strip_speaker(answer) if asked.group(1) else _DEADLINE.sub(" ", strip_speaker(answer))
    words = {stem(fold(word)) for word in re.findall(r"[^\W_]+", body)}
    if any(related(a, w) for a in alternatives for w in words):
        return True
    kinds = {kind for part in asked.groups()[1:] for kind, _ in typed_values(part)}
    return bool(kinds & {kind for kind, _ in typed_values(body)})


def _untyped_names(text: str) -> frozenset[str]:
    """The names and codes a sentence gives that are not themselves typed values (a weekday or a month is)."""
    return frozenset(name for name in _values_named(text) if not typed_values(name))


_COUNT_STOP = frozenset("and or of in on at per for to the a an now each every is are was were by with from".split())


@memo(maxsize=16384)
def _counted(text: str) -> tuple[frozenset[str], ...]:
    """What each number in a sentence counts: its unit and the word or two after it ("a 15 second read timeout",
    "32 GB of RAM", "16 CPU cores"), or money; empty for a bare number ("raise it to 12")."""
    body = strip_speaker(text)
    numbers = [(found.start(), found.end(), re.sub(r"[,.](?=\d{3}\b)|[.,]$", "", found.group(0)))
               for found in re.finditer(r"(?<![\w.,:])\d(?:[\d,.]*\d)?", body)]
    taken: set[int] = set()
    out = []
    for kind, value in typed_values(text):
        if kind not in _NUMERIC_KINDS:
            continue
        things: set[str] = set()
        if kind == "money":
            out.append(frozenset({"money"}))
            continue
        if kind == "quantity":
            things.add(value.split(":", 1)[0])
        digits = value.split(":", 1)[-1]
        spot = next((n for n in numbers if n[2] == digits and n[0] not in taken), None)
        if spot is not None:
            taken.add(spot[0])
            words = re.findall(r"[^\W\d_]+|[^\w\s]", body[spot[1]:])
            if words and words[0] == "-":
                words = words[1:]
            if kind == "quantity" and words and words[0].isalpha():
                words = words[1:]  # the unit as written
            if words and fold(words[0]) == "of":
                words = words[1:]
            for word in words[:2]:
                if not word.isalpha() or fold(word) in _COUNT_STOP:
                    break
                things.add(stem(fold(word)))
        out.append(frozenset(things))
    return tuple(out)


def said_again(a: str, b: str) -> bool:
    """One fact said twice: the same thing (one sentence's subject words are among the other's) with the same
    values (one's are among the other's). Another thing that happens to share a value ("the printer code is 4821"
    beside "the office entry code is 4821") is not a repetition."""
    va, vb = set(typed_values(a)), set(typed_values(b))
    if not va and not vb:
        va, vb = set(_values_named(a)), set(_values_named(b))  # no typed value: the names and codes they state
    if not (va and vb) or not (va <= vb or vb <= va):
        return False
    ta, tb = anchor_terms(a), anchor_terms(b)
    return bool(ta and tb) and (ta <= tb or tb <= ta)


# Words that frame a change rather than name what changed ("moved", "update", "now", ...): not anchors.
CUE_WORDS = frozenset(stem(w) for w in (
    "actually", "update", "updated", "correction", "scratch", "second", "thought", "sorry", "meant", "wait", "news",
    "good", "heads", "now", "new", "these", "days", "nowadays", "anymore", "longer", "going", "forward", "starting",
    "effective", "since", "moved", "move", "moving", "pushed", "push", "back", "postponed", "rescheduled", "delayed",
    "raised", "raise", "lowered", "increased", "decreased", "reduced", "bumped", "upped", "upgraded", "changed",
    "change", "switched", "switch", "renamed", "extended", "shortened", "cut", "swapped", "migrated", "transferred",
    "reassigned", "went", "took", "taken", "takes", "over", "handed", "replaced", "replace", "succeeded", "after",
    "all", "revert", "reverted", "return", "returned", "same", "yesterday", "today", "tomorrow", "week", "starting",
    "from", "instead", "rather", "think", "decided", "going", "plan", "planned", "hey", "fyi", "note", "reminder"))
_PERSON_STOP = frozenset({"I", "I'm", "I've", "I'd", "I'll", "OK", "Ok", "The", "A", "An", "We", "Our", "My", "You",
                          "Your", "They", "It", "This", "That", "These", "Those", "Please", "Also", "Update", "Note",
                          "Actually", "Heads", "Good", "So", "But", "And", "Then", "Now", "Today", "Tomorrow", "Yesterday",
                          "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January",
                          "February", "March", "April", "May", "June", "July", "August", "September", "October",
                          "November", "December", "Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays",
                          "Saturdays", "Sundays", "Dr", "Mr", "Mrs", "Ms", "Sorry", "Scratch", "Forget", "Correction",
                          "Security", "Reminder", "FYI"})
_NAME_RE = _Lazy(r"(?<![\w.'-])([A-ZÅÄÖÉÜ][a-zåäöéüæøß]{1,24})(?:'s|’s)?\b")
_NP_STOP = _Lazy(r"^(?:is|are|was|were|be|been|has|have|had|got|gets|will|would|can|could|should|must|may|might|"
                      r"to|for|at|on|in|with|from|of|by|about|into|onto|over|after|before|until|than|that|which|who|"
                      r"and|or|but|so|then|now|also|still|just|only|moved|moves|move|runs|run|takes|take|leaves|"
                      r"leave|departs|starts|ends|costs|uses|use|used|needs|stays|goes|went|did|does|do|owns|took|"
                      r"keeps|keep|lives|deploys|deploy|got|get|covers|sends|ships|pays|gets|requires|contains|"
                      r"supports|expires|renews|meets|returns|happens|comes|works|charges|opens|closes|arrives|"
                      r"lasts|includes|holds)$", re.I)
_NP_LEAD = _Lazy(r"^(?:(?:actually|update|correction|note|fyi|heads up|good news|bad news|reminder|ok(?:ay)?|so|"
                      r"well|hey|sorry)\b[\s,:!-]*)+", re.I)
# Nouns that name an attribute of a thing, not which thing ("the minimum *length*", "the swimming *lessons*").
ATTRIBUTE_NOUNS = frozenset(stem(w) for w in (
    "length", "size", "time", "times", "date", "dates", "day", "days", "price", "cost", "amount", "number", "count",
    "limit", "minimum", "maximum", "max", "min", "version", "name", "address", "owner", "schedule", "deadline",
    "budget", "dose", "dosage", "level", "rate", "total", "value", "setting", "lesson", "lessons", "class",
    "classes", "session", "sessions", "appointment", "appointments", "slot", "plan", "location", "place", "venue",
    "room", "hour", "hours", "duration", "period", "frequency", "interval", "start", "end", "target", "default",
    "booking", "bookings", "reservation", "reservations"))


@memo(maxsize=16384)
def _names(text: str) -> frozenset[str]:
    """Capitalised names inside a sentence (not its first word): people, places, products."""
    out = set()
    for match in _NAME_RE.finditer(text):
        word = match.group(1)
        if match.start() == len(text) - len(text.lstrip()) or word in _PERSON_STOP:
            continue
        out.add(word.casefold())
    return frozenset(out)


def _possessive_free(word: str) -> str:
    return word[:-2] if word.endswith(("'s", "’s")) else word


_OWNER_LEAD = _Lazy(r"^([A-ZÅÄÖÉÜ][a-zåäöéüæøß]{1,24})(?:'s|’s)\s+(?=[^\W\d_])")
_NOT_OWNERS = frozenset({"There", "Here", "What", "Who", "Where", "When", "How", "He", "She", "Let", "One",
                         "Everything", "Everyone", "Everybody", "Nothing", "Nobody", "Something", "Someone"})


@memo(maxsize=16384)
def _owner(text: str) -> frozenset[str]:
    """Extract a leading possessive name from the subject."""
    lead = _OWNER_LEAD.match(_NP_LEAD.sub("", strip_speaker(text).strip()))
    if lead is None or lead.group(1) in _PERSON_STOP or lead.group(1) in _NOT_OWNERS:
        return frozenset()
    return frozenset({lead.group(1).casefold()})


def anchor_terms(text: str) -> set[str]:
    """What a sentence is about once its values and change wording are set aside (stems, possessives dropped)."""
    return set(_anchor_terms(text))


@memo(maxsize=16384)
def _anchor_terms(text: str) -> frozenset[str]:
    out = set()
    for t in terms(strip_speaker(text)):
        t = _possessive_free(t)
        if t.isdigit() or len(t) < 3:
            continue
        s = stem(t)
        if s in CUE_WORDS or s in GENERIC or t in _MONTH_NUMBER or t in _WORD_NUMBERS or re.fullmatch(
                r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?|am|pm|\d.*", t):
            continue
        out.add(s)
    return frozenset(out)


_SAME_THING = [frozenset(stem(w) for w in group) for group in (
    ("trash", "garbage", "rubbish", "waste", "bins"), ("pickup", "collection"),
    ("salary", "pay", "payday", "payroll", "paycheck", "wage", "wages"), ("internet", "broadband", "wifi"),
    ("flight", "plane"), ("flat", "apartment"))]
_SAME_INDEX = {w: group for group in _SAME_THING for w in group}


@memo(maxsize=65536)
def related(a: str, b: str) -> bool:
    """Same stem, one a prefix of the other of at least five letters ("depart" / "departure"), or two everyday words
    for one thing ("trash" / "garbage")."""
    if a == b:
        return True
    if b in _SAME_INDEX.get(a, ()):
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 3 and long in (short + "s", short + "es"):
        return True  # "runs" / "run": the stemmer keeps short words whole
    if len(short) >= 4 and short.endswith("e") and long == short[:-1] + "ing":
        return True  # "take" / "taking", "come" / "coming": too short for the stemmer to strip
    return len(short) >= 5 and long.startswith(short)


def shared_related(a: set[str], b: set[str]) -> set[str]:
    return {x for x in a if any(related(x, y) for y in b)}


_DETERMINER = _Lazy(r"^(?:the|our|my|your|their|his|her|this|that|these|those)\s+", re.I)
# A leading "this term", "next week": when, not which thing ("This term school starts at 8:30").
_LEAD_UNIT = _Lazy(r"^(?:this|next|last)\s+(?:term|week|month|year|quarter|semester|season|summer|winter|spring|"
                   r"autumn|fall|sprint|cycle|time|morning|evening|weekend)\b,?\s+", re.I)
_NOT_QUALIFIERS = frozenset(stem(w) for w in ("new", "old", "current", "previous", "same", "updated", "latest",
                                               "actual", "now"))


@memo(maxsize=16384)
def topic_phrase(text: str) -> tuple[str, frozenset[str]]:
    """(head, qualifiers) of the noun phrase a sentence opens with ("The checkout tests take ..." -> ("test",
    {"checkout"})), or ('', {}) when it does not open with one. Used only to tell two different things of one
    kind apart; it stops at the first verb-like word."""
    body = _LEAD_UNIT.sub("", _NP_LEAD.sub("", strip_speaker(text).strip()), count=1)
    lead = _DETERMINER.match(body)
    if not lead:
        return "", frozenset()
    words = []
    for raw in re.findall(r"[\w'’.-]+|[^\w\s]", body[lead.end():]):
        word = raw.strip(".")
        if not word or not re.match(r"\w", word) or _NP_STOP.match(word) or any(c.isdigit() for c in word) or \
                len(word) > 3 and word.endswith(("ed", "ing")):
            break
        words.append(word)
        if len(words) >= 4:
            break
    content = [stem(_possessive_free(fold(w))) for w in words if fold(w) not in _SUBJECT_STOP]
    # "the new address" is the address; "the return flight" is not the outbound one.
    content = [w for w in content if w not in _NOT_QUALIFIERS]
    if not content:
        return "", frozenset()
    # Attribute words before the head say what about the thing, not which thing ("the minimum password *length*
    # limit"), unless they are all there is ("the *settings* tests" beside "the checkout tests" are two things).
    qualifiers = frozenset(c for c in content[:-1] if c not in ATTRIBUTE_NOUNS)
    return content[-1], qualifiers or frozenset(content[:-1])


@memo(maxsize=16384)
def different_things(new_text: str, old_text: str) -> bool:
    """Distinguish subjects by their names, owners and qualifiers even if their head nouns match."""
    a, b = _names(new_text) | _owner(new_text), _names(old_text) | _owner(old_text)
    if a and b and not a & b:
        return True
    head_a, mods_a = topic_phrase(new_text)
    head_b, mods_b = topic_phrase(old_text)
    if head_a and head_b and related(head_a, head_b) and mods_a and mods_b and not shared_related(set(mods_a),
                                                                                              set(mods_b)):
        return True
    return False


@memo(maxsize=16384)
def different_qualifiers(new_text: str, old_text: str) -> bool:
    """Check for distinct qualifiers or owners of the same head noun."""
    owner_a, owner_b = _owner(new_text), _owner(old_text)
    if owner_a and owner_b and owner_a != owner_b:
        return True
    head_a, mods_a = topic_phrase(new_text)
    head_b, mods_b = topic_phrase(old_text)
    return bool(head_a and head_b and related(head_a, head_b) and mods_a and mods_b and
                not shared_related(set(mods_a), set(mods_b)))


_THING_TOKEN = _Lazy(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]")
_DEFINITE = frozenset("the our my your their his her its this that these those".split())
_ARTICLES = frozenset({"a", "an"})
_SPEAKERS = frozenset({"i", "we", "you"})
_STANDS_FOR = frozenset("it he she they there here this that these those one".split())
_OBJECT_PRONOUNS = frozenset("us me it them him her you this that these those everything everyone".split())
_CLAUSE_WORDS = frozenset("and or but so because since although though that which who whom whose when while if then "
                          "than as".split())
_VERB_ASIDES = frozenset("now also just still already finally then again not only always never soon currently "
                         "recently back up down over off out away forward even really instead anymore today tomorrow "
                         "yesterday tonight everywhere anywhere elsewhere altogether".split())
_MODALS = frozenset("will would can could should shall must may might won't can't wouldn't couldn't shouldn't".split())
_COPULAS = frozenset("is are was were be been am isn't aren't wasn't weren't".split())
_OF_THE_THING = frozenset({"of", "for"})
_OF_THE_ROLE = frozenset({"of", "for", "in", "at"})
_PREDICATE = _Lazy(
    r"^(?:is|are|was|were|be|been|being|am|has|have|had|having|got|gets|get|will|would|can|could|should|shall|must|"
    r"may|might|do|does|did|go|goes|went|come|comes|came|run|ran|live|start|take|took|move|moves|moving|leave|left|"
    r"say|says|said|tell|tells|told|write|writes|wrote|send|sent|give|gives|gave|put|puts|cut|cuts|set|sets|make|"
    r"makes|made|kept|held|began|rose|fell|paid|brought|bought|sold|chose|quit|quits|shut|shuts|want|wants|prefer|"
    r"prefers|handle|handles|host|hosts|own|supply|supplies|use|need|keep|" + _THIRD_PERSON +
    r"|[a-z]{2,}ed|(?:is|are|was|were|does|do|did|has|have|had|wo|ca|would|could|should|must)n['’]t)$", re.I)
# After such a verb a pronoun is whom the thing is for, not what is acted on: "Spotify costs us 189 a month".
_STATE_VERB = _Lazy(r"^(?:costs?|charges?|charged|bills?|billed|takes|took|saves?|saved|gives?|gave|allows?|"
                    r"allowed|lets|owes?|owed)$", re.I)
_LABEL = _Lazy(r"^([^:.!?,;]{2,48}):\s+(?=\S)")
_POLITE_LEAD = _Lazy(r"^(?:(?:please|then|so|now|ok(?:ay)?|and|also|just)\b[\s,]+)+", re.I)
# Verbs that only help another verb or join a description: never the name of a thing ("has moved", "is closed"),
# unlike a verb that is also a noun ("My parental *leave* starts ...", "The morning *runs* take an hour").
_AUXILIARY = _Lazy(r"^(?:is|are|was|were|be|been|being|am|has|have|had|having|got|gets|get|will|would|can|could|should|"
                   r"shall|must|may|might|do|does|did|[a-z]+n['’]t)$", re.I)
# A phrase set before the sentence proper: "With the new payroll system, payday is the 27th".
_LEAD_PHRASE = _Lazy(r"^(?:with|because of|due to|thanks to|after|before|during|since|given|for|in|on|at|by|as of|"
                     r"from|starting)\b[^,:;.!?]{1,60},\s+(?=\S)", re.I)
_MINE = "@me"
_VALUE_WORD = _Lazy(r"^(?:\d+(?:st|nd|rd|th)?|(?:mon|tues|wednes|thurs|fri|satur|sun)days?|" + _MONTH + r")$", re.I)


@dataclass(frozen=True)
class Things:
    # The words of each thing the sentence names. A phrase that names its thing by a value ("the 18 percent
    # figure", "the 7:42 bus") holds that number too, as "#18": it refers to whatever states that value.
    phrases: tuple[frozenset[str], ...] = ()
    agent: frozenset[str] = frozenset()  # who acts on a thing the sentence leaves unnamed ("SJ rebooked us")
    verbs: frozenset[str] = frozenset()  # what the sentence says of its thing ("leaves"): no name of a thing
    opens: frozenset[str] = frozenset()  # the phrase the sentence opens with, when it opens with one
    # Definite things the sentence mentions in passing, after a preposition ("more time for *the housing form*").
    # They do not say what the sentence is about, only that it speaks of them.
    also: tuple[frozenset[str], ...] = ()
    standing: bool = False


def _contracted(tokens: Sequence[str], j: int) -> bool:
    """Distinguish a contracted verb from a possessive suffix."""
    found = re.search(r"['’](s|re|ll|ve|d|m|t)$", tokens[j], re.I)
    if found is None:
        return False
    if found.group(1).casefold() != "s":
        return True
    base = fold(tokens[j][:found.start()])
    if base in _STANDS_FOR or base in _SPEAKERS or base in ("let", "what", "who", "where", "how", "when"):
        return True
    after = fold(tokens[j + 1]) if j + 1 < len(tokens) else ""
    if not after or not after[0].isalpha():
        return True
    if after.endswith("ing"):
        return not (j + 2 < len(tokens) and (_PREDICATE.match(tokens[j + 2]) or _contracted(tokens, j + 2)))
    return after in _DEFINITE or after in _ARTICLES or after in _PREPOSITIONS or after in _VERB_ASIDES or \
        after in ("been", "going", "got", "gone", "due", "no")


def _thing_phrase(tokens: Sequence[str], i: int, *, lead: bool, determined: bool = False,
                  joins: frozenset[str] = _OF_THE_THING) -> tuple[list[str], int]:
    """The words of the noun phrase that starts at token ``i`` and where it ends: up to a verb, a value (a
    number), a new clause or, after the verb, a word that leads on to something else ("to", "from", "back").
    ``determined``: the phrase follows a determiner, so its first word is no verb ("my *leave*", "the *move*")."""
    words: list[str] = []
    j, joined = i, False
    while j < len(tokens) and len(words) < 8:
        raw = tokens[j]
        low = fold(raw)
        if not raw[0].isalnum():
            if raw in "'’" and words:  # "the kids' school"
                j += 1
                continue
            break
        if raw[0].isdigit() and not any(c.isalpha() for c in raw) or re.fullmatch(r"\d+(?:st|nd|rd|th)", low):
            break
        if low in _DEFINITE or low in _ARTICLES:
            if not joined or low in _ARTICLES and not lead:
                break  # ("swapped my laptop for *a* MacBook": what it was swapped for, not which laptop)
            j, joined = j + 1, False
            continue
        if low in _CLAUSE_WORDS or _contracted(tokens, j):
            break
        if low in _VERB_ASIDES:
            if not lead:
                break  # "pushed the deadline *back*", "put the price *up*"
            j += 1  # "The cleaner *now* has ..."
            continue
        if low in _PREPOSITIONS:
            after = tokens[j + 1] if j + 1 < len(tokens) else ""
            if not after or not after[0].isalpha() or not (lead or low in joins):
                break
            j, joined = j + 1, True
            continue
        if not lead and _VALUE_WORD.match(raw):
            break  # "booked the car for *Thursday*": a value, not which car
        if _PREDICATE.match(raw) and not (raw[0].isupper() and j > i) and not (determined and not words):
            # A verb, unless it is one that is also a noun and the verb follows ("My parental leave starts ...").
            after = tokens[j + 1] if j + 1 < len(tokens) else ""
            if _AUXILIARY.match(raw) or not (after and _PREDICATE.match(after)) or not words:
                break
        words.append(raw)
        j, joined = j + 1, False
    return words, j


def _thing_words(raw_words: Sequence[str]) -> frozenset[str]:
    out = set()
    last = max((at for at, raw in enumerate(raw_words) if raw[:1] not in "#@"), default=-1)
    for at, raw in enumerate(raw_words):
        low = _possessive_free(fold(raw))
        if raw.startswith(("#", "@")):
            out.add(raw)  # the number a phrase names its thing by; whose thing it is
            continue
        if raw.endswith(("'s", "’s")) and raw[0].isupper() and len(low) > 1 and at < last:
            out.add("@" + low)
        if len(low) < 2 or low in STOPWORDS and not raw.isupper() or re.fullmatch(r"\d+(?:st|nd|rd|th)?", low):
            continue
        if len(low) < 3 and not (raw.isupper() or any(c.isdigit() for c in raw) or at == 0 and raw[0].isupper()):
            continue
        out.add(stem(low))
    return frozenset(out)


@memo(maxsize=16384)
def things(text: str, subject: str = "") -> Things:
    """The things a sentence names (see above); ``subject`` is its stored slot subject, read when the sentence
    itself yields no phrase ("Use Postgres for *the main database*")."""
    body = _LEAD_UNIT.sub("", _LEAD_TIME.sub("", _NP_LEAD.sub("", strip_speaker(text).strip()), count=1), count=1)
    label = _LABEL.match(body)
    if label is not None and not any(_PREDICATE.match(w) for w in re.findall(r"[^\W_]+(?:['’][^\W_]+)*",
                                                                             label.group(1))):
        body = body[label.end():]  # "Summer hours: the gym opens at 7:00": a heading, then the sentence
    body = _POLITE_LEAD.sub("", _LEAD_PHRASE.sub("", body, count=1))
    tokens = _THING_TOKEN.findall(body)
    phrases: list[frozenset[str]] = []
    agent: frozenset[str] = frozenset()
    if not tokens:
        return Things()
    also = tuple(named for named in (
        _thing_words(_thing_phrase(tokens, at + 2, lead=False, determined=True)[0])
        for at in range(len(tokens) - 2)
        if fold(tokens[at]) in _PREPOSITIONS and fold(tokens[at + 1]) in _DEFINITE) if named)
    first = fold(tokens[0])
    base = re.split(r"['’]", first)[0]
    lead: frozenset[str] = frozenset()
    unlisted = ""
    j = 0
    speaker = base in _SPEAKERS and not tokens[0].isupper() or base == "i"
    stands_for = False
    if speaker:
        j = 0 if _contracted(tokens, 0) else 1
    elif base in _STANDS_FOR and not (tokens[0].isupper() and len(tokens[0]) > 1) and (
            _contracted(tokens, 0) or base not in _DEFINITE or len(tokens) < 2 or
            _PREDICATE.match(tokens[1]) or fold(tokens[1]) in _VERB_ASIDES):
        stands_for = True  # "It leaves ...", "they moved it", "she's the release manager ..."
        j = 0 if _contracted(tokens, 0) else 1
    else:
        start = 1 if first in _DEFINITE else 0
        numbers = []
        while start and start < len(tokens) and re.fullmatch(r"\d+|[:.]", tokens[start]):
            numbers += ["#" + tokens[start]] if tokens[start][0].isdigit() else []
            start += 1  # "the 7:42 bus", "the 18 percent figure"
        words, j = _thing_phrase(tokens, start, lead=True, determined=bool(start))
        words = words and numbers + words + ([_MINE] if first in ("my", "our") else [])
        confirmed = j < len(tokens) and bool(_PREDICATE.match(tokens[j]) or _contracted(tokens, j))
        if not confirmed and j < len(tokens) and len(words) >= 2 and words[-1].islower() and (
                words[-1].endswith(("s", "ed")) and (fold(tokens[j]) in _DEFINITE or fold(tokens[j]) in _OBJECT_PRONOUNS)
                or tokens[j][0].isdigit()):
            if not tokens[j][0].isdigit() or words[-1].endswith(("s", "ed")):
                unlisted = fold(words[-1])
            words = words[:-1]
            confirmed = True
        elif not confirmed and start == 0 and len(tokens) > 1 and first not in _PREPOSITIONS and \
                first not in _CLAUSE_WORDS and (
                fold(tokens[1]) in _DEFINITE or re.search(r"['’]s$", tokens[1]) and not _contracted(tokens, 1)):
            words, j, confirmed = [], 1, True  # "Raise the limit ...", "Got the letter ...": it opens with a verb
        if not confirmed:
            return Things(tuple(p for p in (_thing_words(re.findall(r"[^\W_]+", subject)),) if p), also=also)
        lead = _thing_words(words)
    # The verb and what goes with it ("is now", "has been moved", "might lower", "is raising", "pick up").
    copula, verbs, k = False, 0, j
    main = unlisted  # the last word of the verb: "costs" in "costs us", "moved" in "has moved us"
    said: set[str] = {unlisted} - {""}  # the words of the verb: what is said of the thing
    if (speaker or stands_for) and j == 0:
        copula, verbs, k = bool(re.search(r"['’](?:s|re|m)$", tokens[0], re.I)), 1, 1
    while k < len(tokens) and k - j < 6:
        low = fold(tokens[k])
        if _PREDICATE.match(tokens[k]) or _contracted(tokens, k):
            copula = low in _COPULAS or bool(re.search(r"['’](?:s|re|m)$", tokens[k], re.I))
            verbs += 1
            main = low
            said.add(low)
            if low in _MODALS and k + 1 < len(tokens) and tokens[k + 1][0].isalpha() and \
                    fold(tokens[k + 1]) not in _DEFINITE and fold(tokens[k + 1]) not in _OBJECT_PRONOUNS:
                k, copula = k + 1, fold(tokens[k + 1]) in _COPULAS  # "might lower", "will be"
                main = fold(tokens[k])
                said.add(main)
        elif low in _VERB_ASIDES:
            pass
        elif (verbs and low.endswith("ing") or (speaker or not lead and not stands_for) and not verbs) and \
                tokens[k][0].isalpha() and low not in _DEFINITE and low not in _OBJECT_PRONOUNS and \
                low not in _ARTICLES and low not in _PREPOSITIONS:
            copula, verbs = False, verbs + 1  # "is raising"; after "We"/"I" or at the start, a verb of any kind
            main = low
            said.add(low)
        else:
            break
        k += 1
    if copula and k < len(tokens) and tokens[k].isalpha() and tokens[k].islower() and \
            fold(tokens[k]) not in _DEFINITE and fold(tokens[k]) not in _ARTICLES and \
            fold(tokens[k]) not in _PREPOSITIONS and fold(tokens[k]) not in _OBJECT_PRONOUNS:
        said.add(fold(tokens[k]))  # "is *due* on May 2", "is *booked* for Thursday": said of the thing as a verb is
    # What is said of a thing: the verb of a sentence that opens with its thing or with a word that stands for
    # one ("The bus leaves ...", "It leaves ..."). Where the speaker opens ("I run 5 km ...", "We deploy on
    # Fridays") or a verb does ("Raise the limit ..."), the verb is itself what the sentence is about.
    told = frozenset(stem(_possessive_free(word)) for word in said if word not in STOPWORDS and len(word) > 2) \
        if lead or stands_for else frozenset()
    unnamed = False
    if k < len(tokens):
        low = fold(tokens[k])
        after = fold(tokens[k + 1]) if k + 1 < len(tokens) else ""
        determiner = low in _DEFINITE and not (low in _OBJECT_PRONOUNS and (
            not after or not after[0].isalpha() or after in _PREPOSITIONS or bool(_PREDICATE.match(after))))
        possessive = bool(re.search(r"['’]s$", tokens[k])) and not _contracted(tokens, k)
        if determiner or possessive:
            start = k + 1 if determiner else k
            numbers = []
            while determiner and start < len(tokens) and re.fullmatch(r"\d+|[:.]", tokens[start]):
                numbers += ["#" + tokens[start]] if tokens[start][0].isdigit() else []
                start += 1  # "the 7:42 bus"
            words, _ = _thing_phrase(tokens, start, lead=False, determined=True,
                                     joins=_OF_THE_ROLE if copula else _OF_THE_THING)
            named = _thing_words(words and numbers + words + ([_MINE] if low in ("my", "our") else []))
            if named:
                phrases.append(named)
                unnamed = not copula and not _identifying(named)
        elif low in _OBJECT_PRONOUNS and not copula and not _STATE_VERB.match(main):
            # ("Spotify costs us 189 a month": whom it is for, after a verb of state; the thing is Spotify)
            unnamed = True
            if lead:
                return Things((), lead, told, also=also)  # "The airline moved us ...": the one acting, no thing named
    if lead:
        phrases.insert(0, lead)
        if unnamed:
            agent = lead  # "TAP changed our booking: ...": the thing is named by an attribute only
    if not phrases and subject:
        phrases.append(_thing_words(re.findall(r"[^\W_]+", subject)))
    standing = main in ("is", "are", "has", "have") or main.endswith("s") and not main.endswith(("ss", "us")) and \
        main != "was"
    return Things(tuple(p for p in phrases if p), agent, told, lead, also, bool(lead) and standing)


def _identifying(words: frozenset[str]) -> frozenset[str]:
    """The words of a phrase that say which thing it is: not what attribute of it ("price", "deadline"), not a
    word that fits anything ("plan", "new")."""
    return frozenset(w for w in words if w not in ATTRIBUTE_NOUNS and w not in GENERIC and w not in UNIT_WORDS and
                     w not in _NOT_QUALIFIERS and w[:1] not in "#@")


@memo(maxsize=16384)
def _mentioned(text: str) -> frozenset[str]:
    body = strip_speaker(text)
    return frozenset({stem(_possessive_free(t)) for t in terms(body)} |
                     {code.casefold() for code in re.findall(r"(?<![\w-])[A-ZÅÄÖ]{2,6}(?![\w-])", body)} |
                     {name.casefold() for name in re.findall(r"(?<![\w-])[A-ZÅÄÖ][a-zåäö](?![\w'’-])", body)})


def _own(phrase: frozenset[str], other: str) -> frozenset[str]:
    """The identifying words of a phrase that another sentence mentions nowhere, in any of their forms. None for
    a phrase that names its thing by a number the other sentence gives ("The 18 percent figure was wrong" after
    "... improved onboarding speed by 18 percent"): it speaks of what that sentence says."""
    numbers = {word[1:] for word in phrase if word.startswith("#")}
    if numbers and numbers & set(re.findall(r"\d+", strip_speaker(other))):
        return frozenset()
    said = _mentioned(other)
    return frozenset(w for w in _identifying(phrase) if not any(related(w, have) for have in said))


def _owners(phrase: frozenset[str]) -> frozenset[str]:
    return frozenset(word for word in phrase if word.startswith("@"))


def _cannot_be_one(p: frozenset[str], a: str, q: frozenset[str], b: str) -> bool:
    """Can a thing named ``p`` in sentence ``a`` not be the thing named ``q`` in sentence ``b``? Each has a word of
    its own that the other sentence mentions nowhere, or each names an owner and they share none."""
    mine, theirs = _owners(p), _owners(q)
    return bool(mine and theirs and not mine & theirs) or bool(_own(p, b) and _own(q, a))


@memo(maxsize=16384)
def told_apart(a: str, a_subject: str, b: str, b_subject: str) -> bool:
    """Are two sentences about different things, as far as their words establish it (see above)?"""
    mine, theirs = things(a, a_subject), things(b, b_subject)
    if mine.agent and theirs.agent:
        return bool(_own(mine.agent, b) and _own(theirs.agent, a))
    if not mine.phrases or not theirs.phrases:
        return False
    return all(_cannot_be_one(p, a, q, b) for p in mine.phrases for q in theirs.phrases)


@memo(maxsize=16384)
def own_entries(a: str, a_subject: str, b: str, b_subject: str) -> bool:
    """Check whether the sentences describe separate entries in a list. A change of speaker alone does not distinguish entries."""
    mine, theirs = set(typed_values(a)), set(typed_values(b))
    if mine & theirs or not {kind for kind, _ in mine} & {kind for kind, _ in theirs}:
        return False
    x, y = things(a, a_subject), things(b, b_subject)
    return x.standing and y.standing and _cannot_be_one(x.opens, a, y.opens, b)


def said_words(text: str, subject: str = "") -> frozenset[str]:
    """The words of a sentence's verb ("leaves", "opens"): what it says of its thing. Two lines that share only
    such a word share no thing."""
    return things(text, subject).verbs


@memo(maxsize=16384)
def change_cue(sentence: str) -> str:
    """Which kind of change wording a person's sentence carries: '' none, or explicit / takeover / reversal /
    discourse / temporal (strongest first)."""
    s = strip_speaker(sentence.strip())
    if DISCOURSE.match(s):
        return "discourse"
    if TAKEOVER.search(s):
        return "takeover"
    if CHANGE_TO.search(s) or CORRECTION.search(s):
        return "explicit"  # before reversal: "pushed the deadline back to May 4" is a change, not a reversal
    if REVERSAL.search(s):
        return "reversal"
    if TEMPORAL.search(s):
        return "temporal"
    return ""


@memo(maxsize=16384)
def tentative(sentence: str) -> bool:
    """A hedged, conditional or reported possibility ("might move", "if ... could", "asking whether"): it keeps
    what is in force and replaces nothing."""
    s = strip_speaker(sentence.strip())
    return bool(HEDGE.search(s) or HEDGE_MAY.search(s) or HYPOTHETICAL.match(s))


@memo(maxsize=16384)
def same_subject(new: str, old: str) -> bool:
    """Match subject terms when only the wording of an attribute differs."""
    if not new or not old:
        return False
    if fold(new) == fold(old):
        return True
    a = {stem(_possessive_free(t)) for t in terms(new)} - GENERIC
    b = {stem(_possessive_free(t)) for t in terms(old)} - GENERIC
    if not a or not b:
        return False
    if not shared_related(a, b):
        return False
    extra_new = {t for t in a if not any(related(t, x) for x in b)}
    extra_old = {t for t in b if not any(related(t, x) for x in a)}
    return extra_new <= ATTRIBUTE_NOUNS and extra_old <= ATTRIBUTE_NOUNS


@dataclass
class Item:
    kind: str
    authority: str
    text: str
    start: int
    end: int
    line: int
    subject: str = ""
    value: str = ""
    rejected: str = ""
    status: str = "current"
    correction: bool = False
    reason: str = ""
    change: str = ""  # the change wording a person's item carries (see change_cue); '' for none
    tentative: bool = False  # hedged or conditional: replaces nothing
    additive: bool = False  # "also", "too": adds to what holds, replaces nothing by its values
    context: str = ""  # the whole sentence of a clause (not stored): what "..., so use psycopg3 instead" replaces
    said: str = ""  # for a sentence that turns from the past to the present, the part that speaks of now (not stored)
    # A negative assessment can withdraw a claim without reversing a decision.
    judgement: bool = False


@memo(maxsize=16384)
def present_part(sentence: str) -> str:
    """Keep the current part of a statement and omit purely historical text."""
    past = HISTORICAL.search(sentence)
    if not past:
        return sentence
    turn = PRESENT_TURN.search(sentence, past.end())
    part = sentence[turn.start():] if turn else ""
    if part and PAST_STATE.search(part) and not PRESENT_WORD.search(part):
        return ""  # "..., but crash reports were unreliable": still only how things were
    return part


def authority_for(role: str, kind: str, origin: str) -> str:
    if kind == "summary" or origin == "generated":
        return "generated"
    if role == "user":
        if origin not in ("human", "host-user", "user"):
            return "host"
        if kind == "user_reply":
            return "user-reply"
        if origin in ("system", "loop_wakeup", "schedule_wakeup", "poll_event", "host-system"):
            return "host"
        return "user"
    if role == "note":
        return "user" if origin in ("api", "cli", "human", "user") else "host"
    return {"assistant": "assistant", "tool": "tool", "file": "file", "system": "host"}.get(role, "host")


def _clean(value: str) -> str:
    value = value.strip().strip("`'\"“”‘’.,;:!?()[]")
    value = _LEAD.sub("", value, count=1) if _LEAD.match(value) else value
    value = re.sub(r"^(?:the|a|an|our|my|your)\s+", "", value.strip(), flags=re.I)
    return value.strip().strip("`'\"“”‘’.,;:!?()[]").strip()


def _rejected_list(value: str) -> str:
    """'both Redis streams and advisory locks' -> 'Redis streams | advisory locks' (each part matched on its own)."""
    value = re.sub(r"^(?:both|either|neither|all of|any of)\s+", "", value.strip(), flags=re.I)
    parts = [_clean(p) for p in _LIST_SPLIT.split(value)]
    parts = [p for p in parts if p and fold(p) not in _SUBJECT_STOP]
    return VALUE_SEP.join(dict.fromkeys(parts)) if len(parts) > 1 else (parts[0] if parts else "")


def values_of(field: str) -> list[str]:
    return [v for v in (field or "").split(VALUE_SEP) if v]


def slots(sentence: str) -> tuple[str, str, str]:
    """(subject, value, rejected) read from explicit sentence shapes; empty strings when absent.

    Several rejected things ("both A and B") are joined with ``VALUE_SEP``; reasons and conditions after the
    chosen or rejected thing are not part of it.
    """
    text = sentence.strip()
    for shape, pattern in SLOT_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        groups = match.groupdict()
        subject = _clean(re.split(r",|;|\s(?:because|after|since|so that|when|unless)\s", groups.get("subject") or "")[0])
        value = _clean(_VALUE_TAIL.sub("", _SLOT_TAIL.sub("", groups.get("value") or "")))
        rejected = _rejected_list(_SLOT_TAIL.sub("", groups.get("rejected") or ""))
        if subject and (fold(subject) in _SUBJECT_STOP or len(subject.split()) > 6 or
                        fold(subject.split()[0]) in _SUBJECT_STOP):
            subject = ""
            if shape == "sv":
                continue
        if value and (fold(value) in _SUBJECT_STOP or fold(value.split()[0]) in ("do", "does", "did", "not")):
            if shape.startswith("v"):
                continue
            value = ""
        if rejected and fold(rejected) in _SUBJECT_STOP:
            rejected = ""
        if value or rejected:
            return subject, value, rejected
    return "", "", ""


SPEAKER = re.compile(r"^(?:[A-ZÅÄÖ][\w.'-]{0,24}(?: [A-ZÅÄÖ][\w.'-]{0,24})?|\[[^\]]{1,30}\])\s?:\s+")


MEANINGFUL_LABELS = frozenset({"todo", "to-do", "fixme", "decision", "decided", "goal", "plan", "update", "correction",
                               "next", "next steps", "question", "answer", "final", "aim", "objective", "target", "mål",
                               "constraint", "rule", "preference", "revised", "revision", "done", "pending", "remaining"})


def strip_speaker(sentence: str) -> str:
    """'Coach: Block two mornings.' -> 'Block two mornings.' (classification only; the source stays exact)."""
    match = SPEAKER.match(sentence)
    if not match or match.group(0).rstrip(": ").strip("[]").casefold() in MEANINGFUL_LABELS:
        return sentence
    return sentence[match.end():]


def classify(sentence: str, authority: str) -> tuple[str, bool]:
    """(kind, is_correction) for one sentence of a given authority; kind '' means not a state item."""
    s = strip_speaker(sentence.strip())
    if len(s) < 3 or s.startswith("```") or authority in ("generated", "host"):
        return "", False
    if authority == "tool":
        return ("observation", False) if TOOL_SIGNAL.search(s) else ("", False)
    if authority == "assistant":
        if s.endswith("?"):
            return ("proposal", False) if PROPOSAL.search(s) else ("", False)
        if ASSISTANT_DONE.search(s):
            return "done", False
        if PROPOSAL.search(s):
            return "proposal", False
        return "", False
    if authority == "file":
        if CONSTRAINT.search(s) or DECISION.match(s):
            return "statement", False
        return "", False
    # A person: user or user-reply.
    request = bool(REQUEST.match(s))
    question = not request and (s.endswith("?") or (bool(WH_START.match(s)) and not s.endswith((".", "!"))))
    if not question and HISTORICAL.search(s):
        # A sentence about the past is judged by what it says of the present, if anything.
        s = present_part(s)
        if not s:
            return "statement", False
    correction = bool(CORRECTION.search(s))
    if correction and WEAK_CORRECTION.search(s) and not STRONG_CORRECTION.search(s):
        # "instead of"/"rather than" decide only in a decision or instruction ("use X instead of Y"),
        # not in a report ("I wrote X instead of Y").
        correction = bool(DECISION.match(s) or INSTRUCTION.match(s) or MODAL.search(s) or REQUEST.match(s))
    if correction and (tentative(s) or request and DISCOURSE.match(s) and not CORRECTION.search(DISCOURSE.sub("", s))):
        # "If the client insists we could move to Aurora", "they might move it to Monday" and "Actually, can you
        # also check the logs?" correct nothing: a hedge or a bare request keeps what is in force.
        correction = False
    if question:
        return ("question" if OPEN_QUESTION.search(s) else "query"), False
    if HISTORICAL.search(s) and not correction:
        return "statement", False
    if HYPOTHETICAL.match(s) and not correction:
        return "", False
    if correction:
        return "correction", True
    if GOAL.match(s):
        return "goal", False
    if PREFERENCE.search(s):
        return "preference", False
    if DONE.search(s) and not re.search(r"\b(?:not|isn'?t|wasn'?t|never|still)\b", s, re.I) and not DONE_HEDGE.search(s):
        return "done", False
    if REJECTION.search(s):
        return "rejection", False
    if CONSTRAINT.search(s):
        return "constraint", False
    if DECISION.match(s) or MODAL_DECISION.match(s):
        return "decision", False
    if TODO.search(s):
        return "todo", False
    if ISSUE.search(s):
        return "issue", False
    if INSTRUCTION.match(s):
        return "instruction", False
    if len(terms(s)) >= 2:
        return "statement", False
    return "", False


def clauses(text: str, span) -> list[tuple[int, int]]:
    """Clause sub-spans of one sentence span (``;`` and ``, and the ...``), each an exact substring."""
    body = text[span.start:span.end]
    if app.restriction(body) or (app.scope(body) and re.match(r"^(?:only |for |in |on |under )", body, re.I)):
        return [(span.start, span.end)]  # a governing phrase must travel with its instruction
    bounds = [(0, 0)]  # (piece start, previous piece end)
    for match in _CLAUSE.finditer(body):
        left = body[bounds[-1][0]:match.start()]
        right = body[match.end():]
        least = 2 if _AND.match(match.group(0)) and _IMPERATIVE_START.match(right) else 3
        if len(left.split()) >= least and len(right.split()) >= least:
            bounds.append((match.end(), match.start()))
    pieces = []
    for index, (begin, _) in enumerate(bounds):
        finish = bounds[index + 1][1] if index + 1 < len(bounds) else len(body)
        piece = body[begin:finish].rstrip(" ;,")
        if piece.strip():
            pieces.append((span.start + begin, span.start + begin + len(piece)))
    return pieces


def extract(text: str, *, role: str, kind: str, origin: str) -> list[Item]:
    authority = authority_for(role, kind, origin)
    if authority in ("generated", "host") or not text:
        return []
    items: list[Item] = []
    spans = sentences(text)
    if authority == "tool":
        spans = spans[:400]
    for span in spans:
        if span.end - span.start > 600:
            continue
        for start, end in (clauses(text, span) if authority in USER_AUTHORITY else [(span.start, span.end)]):
            sentence = text[start:end]
            item_kind, correction = classify(sentence, authority)
            if not item_kind:
                if authority in USER_AUTHORITY and app.restriction(sentence) and not sentence.rstrip().endswith("?"):
                    item_kind = "statement"
                else:
                    continue
            asked = authority in USER_AUTHORITY and bool(REQUEST.match(strip_speaker(sentence).strip())) and \
                sentence.rstrip().endswith("?")
            # What the sentence says of the present: all of it, or for a sentence about the past only what follows
            # its turn to the present (nothing, for plain history).
            said = present_part(strip_speaker(sentence)) if authority in USER_AUTHORITY else strip_speaker(sentence)
            history = authority in USER_AUTHORITY and not said and item_kind == "statement"
            # "Can you rename auth_helper to auth_utils in the login code?" asks for a change; it states none.
            subject, value, rejected = slots(said) if item_kind not in (
                "question", "observation", "issue", "query") and not asked and not history else ("", "", "")
            if item_kind == "rejection" and value and not rejected:
                rejected, value = value, ""
            if item_kind in ("decision", "instruction", "statement", "constraint", "preference") and rejected \
                    and not correction:
                if not value:
                    item_kind = "rejection"
                else:
                    correction = True
                    item_kind = "correction"
            status = "open" if item_kind in ("question", "todo", "goal", "proposal", "issue") else (
                "asked" if item_kind == "query" else "current")
            if history or (item_kind == "statement" and HISTORICAL.search(sentence) and not correction and
                           authority not in USER_AUTHORITY):
                status = "historical"
            line = span.line + text.count("\n", span.start, start)
            item = Item(kind=item_kind, authority=authority, text=sentence, start=start, end=end, line=line,
                        subject=subject, value=value, rejected=rejected, status=status, correction=correction)
            if authority in USER_AUTHORITY and (start, end) != (span.start, span.end):
                item.context = text[span.start:span.end]
            if authority in USER_AUTHORITY and item_kind not in ("question", "query") and not asked and not history:
                if said != strip_speaker(sentence):
                    item.said = said  # a sentence that turns from the past: only this part speaks of now
                rest = JUDGEMENT.sub(" ", said)
                item.judgement = bool(JUDGEMENT.search(said)) and not (
                    CORRECTION.search(rest) or REJECTION.search(rest) or CHANGE_TO.search(rest) or
                    DISCOURSE.match(rest) or (item.context and CORRECTION.search(JUDGEMENT.sub(" ", item.context))))
                item.change = change_cue(said) or (change_cue(item.context) if item.context else "")
                if NEGATED_CHANGE.match(strip_speaker(said)) or REPORTED.search(said):
                    # "Do not switch X to B" refuses a change, and 'The draft said "use B"' reports one: neither
                    # states a change of the speaker's, so neither changes anything that stands.
                    item.change, item.correction = "", False
                    if REPORTED.search(said) and item.kind in ("correction", "rejection", "decision", "instruction"):
                        item.kind, item.value, item.rejected = "statement", "", ""  # (what someone else wrote)
                item.tentative = tentative(said) or bool(item.context and tentative(item.context))
                item.additive = bool(ADDITIVE.search(REASON_CLAUSE.sub("", said)))
            if authority in USER_AUTHORITY and item.kind not in ("question", "query") and not history:
                guard = app.restriction(item.context or sentence)
                if guard:
                    item.status, item.reason, item.tentative = guard, guard, True
                    item.correction = False
                elif db := app.database(sentence):
                    item.kind = "rejection" if db[0] == "withdraw" else "decision"
                    item.subject = "database " + " ".join(sorted(app.scope(sentence)))
                    item.value, item.rejected = ("", db[1]) if db[0] == "withdraw" else (db[1], "")
                if not guard and (slot := app.assignment(sentence)):
                    item.subject, item.value, item.rejected = slot
                    item.kind = "decision" if item.value else "rejection"
                    item.correction = bool(item.rejected)
            items.append(item)
        if authority == "tool" and len(items) >= 12:
            break
    if kind == "user_reply" and not items and text.strip():
        stripped = text.strip()
        offset = text.index(stripped)
        items.append(Item(kind="decision", authority=authority, text=stripped, start=offset,
                          end=offset + len(stripped), line=text.count("\n", 0, offset) + 1, value=stripped))
    return items


def key_terms(value: str) -> set[str]:
    return set(_key_terms(value))


@memo(maxsize=16384)
def _key_terms(value: str) -> frozenset[str]:
    return frozenset(stem(t) for t in terms(value))


def item_terms_of(text: str) -> set[str]:
    """The terms that link one item to others: its content words, without a transcript speaker label."""
    return key_terms(strip_speaker(text))


def distinctive(value: str) -> set[str]:
    return {t for t in key_terms(value) if t not in GENERIC}


def _contains(haystack: str, needle: str) -> bool:
    """Does ``haystack`` mention what ``needle`` names (its distinctive terms, or most of all its terms)?"""
    if not haystack or not needle:
        return False
    a = key_terms(haystack)
    sharp = distinctive(needle)
    if sharp and sharp <= a:
        return True
    b = key_terms(needle)
    return bool(b) and len(a & b) / len(b) >= 0.6


def _content_shared(a: set[str], b: set[str]) -> bool:
    """Do two items share a word for what they are about, not only a number, a change word or a unit ("On second
    thought, the 10:35 is better" and "the tests take 10 seconds" share none)?"""
    return any(not t.isdigit() and t not in CUE_WORDS and t not in UNIT_WORDS and t not in GENERIC for t in a & b)


def overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def apply(conn: sqlite3.Connection, event_id: int, ts: float, items: list[Item], *,
          previous_assistant=None, previous_user=None, text: str | None = None) -> list[int]:
    """Insert one event's items and resolve supersession against the existing state; returns new item ids.

    ``previous_user`` is the person's previous message in the same session: what "scratch that" or "on second
    thought" points at when it repeats none of its words (the earlier sentences of the same message come first).
    Either may be an event id or a zero-argument callable returning one (looked up only when needed)."""
    new_ids: list[int] = []
    for item in items:
        item_terms = sorted(item_terms_of(item.text))
        cursor = conn.execute(
            "INSERT INTO items(event,kind,authority,subject,value,rejected,text,start,end,line,status,reason,ts,terms)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (event_id, item.kind, item.authority, fold(item.subject), item.value, item.rejected, item.text,
             item.start, item.end, item.line, item.status, "correction" if item.correction else item.reason, ts,
             " ".join(item_terms)))
        item_id = int(cursor.lastrowid)
        conn.executemany("INSERT OR IGNORE INTO item_terms(term,item) VALUES(?,?)", [(t, item_id) for t in item_terms])
        if item.authority in LINKING:
            _link(conn, item_id, item_terms, item.kind)
        earlier = list(new_ids)
        new_ids.append(item_id)
        if item.authority in USER_AUTHORITY and item.status not in ("conditional", "scheduled"):
            _resolve(conn, item_id, item, set(item_terms), ts, earlier=earlier, previous_user=previous_user)
    replies = items
    if not replies and previous_assistant is not None and text and affirmative(text.strip()) and len(text) < 200:
        # A bare "Yes, let's do that." states nothing of its own; it still accepts what was just proposed.
        stripped = text.strip()
        offset = text.index(stripped)
        replies = [Item(kind="decision", authority="user", text=stripped, start=offset, end=offset + len(stripped),
                        line=text.count("\n", 0, offset) + 1)]
    if previous_assistant is not None and replies and all(i.authority == "user" for i in replies) and \
            affirmative(replies[0].text) and len(replies) <= 2 and (not text or affirmative(text.strip())):
        assistant = previous_assistant() if callable(previous_assistant) else previous_assistant
        if assistant is not None:
            _accept(conn, event_id, replies, assistant)
    return new_ids


# Items that can replace one another or be replaced: a person's and the assistant's (proposals, reported work).
# Tool and file items are observations; they never take part, so they are not linked and not counted.
LINKING = frozenset({"user", "user-reply", "assistant"})


OPEN_LINK_KINDS = ("question", "proposal", "todo", "issue", "goal")


def _link(conn: sqlite3.Connection, item_id: int, item_terms: Sequence[str], kind: str) -> None:
    """Index one linking item's terms (and, for an open kind, in ``open_terms`` too) and keep each term's exact
    item count (``term_df``)."""
    rows = [(t, item_id) for t in item_terms]
    conn.executemany("INSERT INTO link_terms(term,item) VALUES(?,?)", rows)
    if kind in OPEN_LINK_KINDS:
        conn.executemany("INSERT INTO open_terms(term,item) VALUES(?,?)", rows)
    conn.executemany("INSERT INTO term_df(term,n) VALUES(?,1) ON CONFLICT(term) DO UPDATE SET n=n+1",
                     [(t,) for t in item_terms])


RARE_DF = 150  # a term in more items than this is too common to link items on its own
CANDIDATE_LIMIT = 120
CHANGEABLE = ("statement", "decision", "instruction", "constraint", "preference", "correction", "accepted")


def _related_terms(conn: sqlite3.Connection, item_terms: list[str]) -> set[str]:
    """Stored terms that one of ``item_terms`` extends or is extended by ("departure" / "depart"), five letters
    or more: how a change in other word forms finds what it changes."""
    out: set[str] = set()
    synonyms = sorted({w for term in item_terms for w in _SAME_INDEX.get(term, ())} - set(item_terms))
    if synonyms:
        marks = ",".join("?" * len(synonyms))
        out.update(r[0] for r in conn.execute(f"SELECT term FROM term_df WHERE term IN ({marks})", synonyms))
    for term in item_terms:
        if len(term) < 5 or term.isdigit():
            continue
        prefixes = [term[:n] for n in range(5, len(term))]
        if prefixes:
            marks = ",".join("?" * len(prefixes))
            out.update(r[0] for r in conn.execute(f"SELECT term FROM term_df WHERE term IN ({marks})", prefixes))
        out.update(r[0] for r in conn.execute(
            "SELECT term FROM term_df WHERE term > ? AND term < ? ORDER BY term LIMIT 20", (term, term + "\uffff")))
    return out - set(item_terms)


def _candidates(conn: sqlite3.Connection, item_id: int, item_terms: set[str], ts: float, *,
                kinds: tuple[str, ...] | None = None, related: bool = False) -> list[sqlite3.Row]:
    """Earlier live linking items that share a distinctive term, newest first (at most ``CANDIDATE_LIMIT``).

    A term held by at most ``RARE_DF`` linking items links on its own; when every term is more common, the two
    least common terms link, and their items are read newest first until enough qualify, so the work stays
    bounded however long the history is. ``related`` also links through other forms of a word (a stated
    change)."""
    if not item_terms:
        return []
    terms_sorted = sorted(item_terms)
    if related:
        terms_sorted = sorted(set(terms_sorted) | _related_terms(conn, terms_sorted))
    marks = ",".join("?" * len(terms_sorted))
    df = {row[0]: row[1] for row in conn.execute(f"SELECT term, n FROM term_df WHERE term IN ({marks})", terms_sorted)}
    rare = [t for t in terms_sorted if 0 < df.get(t, 0) <= RARE_DF]
    common = not rare
    if common:
        rare = sorted((t for t in terms_sorted if df.get(t)), key=lambda t: df[t])[:2]
    if not rare:
        return []
    kind_sql, kind_params = "", ()
    if kinds:
        kind_sql = f" AND i.kind IN ({','.join('?' * len(kinds))})"
        kind_params = kinds
    # Looking only for open kinds (what a plain statement can answer or complete): their own, much smaller index.
    table = "open_terms" if kinds and set(kinds) <= set(OPEN_LINK_KINDS) else "link_terms"
    if not common:
        marks = ",".join("?" * len(rare))
        return conn.execute(
            f"SELECT DISTINCT i.* FROM {table} t JOIN items i ON i.id=t.item WHERE t.term IN ({marks}) AND i.id != ? "
            f"AND i.status IN ('current','open') AND i.ts <= ?{kind_sql} ORDER BY i.ts DESC, i.id DESC LIMIT ?",
            (*rare, item_id, ts, *kind_params, CANDIDATE_LIMIT)).fetchall()
    return _newest_linked(conn, table, rare, item_id, ts, kind_sql, kind_params)


def _postings(conn: sqlite3.Connection, table: str, term: str, page: int = 512):
    """One term's linking items, newest (highest id) first, read a page at a time."""
    last = None
    while True:
        if last is None:
            rows = conn.execute(f"SELECT item FROM {table} WHERE term=? ORDER BY item DESC LIMIT ?", (term, page))
        else:
            rows = conn.execute(f"SELECT item FROM {table} WHERE term=? AND item < ? ORDER BY item DESC LIMIT ?",
                                (term, last, page))
        ids = [r[0] for r in rows]
        yield from ids
        if len(ids) < page:
            return
        last = ids[-1]


def _newest_linked(conn: sqlite3.Connection, table: str, link: list[str], item_id: int, ts: float, kind_sql: str,
                   kind_params: tuple) -> list[sqlite3.Row]:
    """The newest ``CANDIDATE_LIMIT`` qualifying items holding any term of ``link``.

    Linking items are numbered in replay order (``indexer`` keeps it so), so the newest are the highest ids: the
    terms' postings are merged newest first and checked in batches until enough qualify. The result is that of the
    full join ordered by (ts, id) descending, without reading every posting."""
    out: list[sqlite3.Row] = []
    batch: list[int] = []
    previous = None

    def flush() -> None:
        marks = ",".join("?" * len(batch))
        rows = conn.execute(f"SELECT i.* FROM items i WHERE i.id IN ({marks}) AND i.id != ? AND i.status IN "
                            f"('current','open') AND i.ts <= ?{kind_sql}", (*batch, item_id, ts, *kind_params))
        out.extend(sorted(rows.fetchall(), key=lambda r: (-r["ts"], -r["id"])))

    for item in heapq.merge(*(_postings(conn, table, term) for term in link), reverse=True):
        if item == previous:
            continue
        previous = item
        batch.append(item)
        if len(batch) >= 256:
            flush()
            batch = []
            if len(out) >= CANDIDATE_LIMIT:
                break
    if batch and len(out) < CANDIDATE_LIMIT:
        flush()
    return out[:CANDIDATE_LIMIT]


def _contains_terms(haystack: set[str], needle: str) -> bool:
    """Does a term set name what ``needle`` names: all its distinctive words, or most of its words, in any of their
    forms ("stop sending PDFs" names "Send invoices as PDF attachments"; "taking the bus", "take the 7:42 bus")?"""
    if not haystack or not needle:
        return False

    def has(term: str) -> bool:
        # Other forms of a word count ("PDFs" / "PDF", "taking" / "take"); an identifier is only itself
        # ("psycopg3" does not name "psycopg2").
        return term in haystack or term.isalpha() and any(other.isalpha() and related(term, other) for other in haystack)

    sharp = distinctive(needle)
    if sharp and all(has(t) for t in sharp):
        return True
    b = key_terms(needle)
    return bool(b) and sum(1 for t in b if has(t)) / len(b) >= 0.6


_DETERMINERS = frozenset({"the", "a", "an", "our", "my", "your", "their", "his", "her", "its", "this", "that",
                          "new", "old", "dr", "mr", "mrs", "ms", "prof", "professor"})


@memo(maxsize=16384)
def _name_leads(value: str) -> frozenset[str]:
    """Return the word preceding each named value, skipping articles and adjacent names."""
    names = _values_named("x " + value)
    low = value.casefold()
    leads = set()
    for name in names:
        at = low.find(name)  # no pattern is built from the text: a compiled pattern would outlive an erasure
        while at > 0 and (low[at - 1].isalnum() or low[at - 1] == "_"):
            at = low.find(name, at + 1)
        if at < 0:
            continue
        before = re.findall(r"[^\W_]+", low[:at])
        while before and (before[-1] in _DETERMINERS or before[-1] in names):
            before.pop()
        leads.add(stem(fold(before[-1])) if before else "")
    return frozenset(leads)


# A change the person reports having made, in the rest of a sentence whose clause only says how things stand
# now ("I renamed the test database, it's shop_ci now").
SAID_CHANGED = _Lazy(r"\b(?:changed|switched|moved|migrated|renamed|replaced|swapped|upgraded|downgraded|transferred|"
                     r"reassigned|rescheduled|postponed|quit|cancell?ed|dropped|stopped)\b", re.I)


def _states_change(item: Item) -> bool:
    """Did the person say they corrected or changed it: in this clause ("actually ...", "switched to ..."), or in
    the rest of its sentence ("We migrated analytics off MySQL last month; it's all in ClickHouse now")? A bare
    "now" says only that something is new."""
    if item.correction or item.change in STATED_CHANGE:
        return True
    rest = item.context or ""
    return bool(rest) and bool(change_cue(rest) in STATED_CHANGE or REJECTION.search(rest) or
                               SAID_CHANGED.search(rest))


_PREPOSITIONS = frozenset(
    "in on at with by for to from of under over near behind inside outside via through into onto off out up down "
    "about around across between within without after before during until since per as".split())


def _plain_form(value: str) -> str:
    """The shape of a plain description: the preposition it opens with ("in the garage", "on vacation"), or ''
    for one that says what the thing is or is like ("our designer", "red")."""
    first = next(iter(re.findall(r"[^\W\d_]+", value.casefold())), "")
    return first if first in _PREPOSITIONS else ""


def _speaks_of(item: Item, old: str) -> bool:
    """Check whether the rest of the later sentence mentions an earlier value."""
    if not item.context:
        return False
    own = {fold(t) for t in terms(strip_speaker(item.said or item.text))}
    rest = {fold(t) for t in terms(strip_speaker(item.context))} - own
    return any(name in rest for name in _values_named("x " + strip_speaker(old)))


def _bearing(item: Item, old_value: str) -> str:
    """Classify a later value as a replacement, an addition or an uncertain change.

    A unique attribute, a conflicting typed value or an explicit correction can
    establish replacement. A time cue alone leaves the earlier claim in force
    when both statements could still apply."""
    if any(stem(t) in ATTRIBUTE_NOUNS for t in terms(item.subject)):
        return "replaces"
    stated = _states_change(item) or _speaks_of(item, old_value)
    new_leads, old_leads = _name_leads(item.value), _name_leads(old_value)
    same_place = new_leads & old_leads
    if "" in same_place or same_place & ATTRIBUTE_NOUNS:
        return "replaces"
    if stated and (same_place or "" in new_leads and old_leads):
        return "replaces"
    if typed_values(item.value):
        if value_conflict(item.value, old_value):
            return "replaces"
        if not same_place:
            return "adds"  # a value of a kind the earlier one does not give: an age beside a colour
    if same_place:
        return "unsure" if item.change else "adds"
    if new_leads or old_leads:
        return "adds"  # a name against a description, or names in different places
    if stated:
        return "replaces"
    if not item.change or _plain_form(item.value) != _plain_form(old_value):
        return "adds"  # no word that anything is new, or another shape of thing to say ("designer" / "on vacation")
    return "unsure"


# Wording that says a thing was changed or corrected, as against a "now", which only says something is new.
STATED_CHANGE = ("explicit", "discourse", "reversal", "takeover")


def _only_now(item: Item, change: str, old_text: str) -> bool:
    """Identify changes supported only by a time cue and a new name."""
    if change != "temporal" or _states_change(item) or _speaks_of(item, old_text):
        return False
    if typed_values(item.text) and value_conflict(item.text, old_text):
        return False
    if item.subject and "" in _name_leads(item.value):
        return False
    said = _NP_LEAD.sub("", strip_speaker(item.said or item.text).strip())
    return not (_HOLDER_FIRST.match(said) and not _ONE_OF_MANY.match(said))


_ONE_OF_MANY = _Lazy(r"^\S+\s+(?:is|are|will be|becomes?)\s+(?:now\s+)?an?\s", re.I)


# What a person chose or laid down, as against what they stated to be so.
CHOICES = frozenset({"decision", "instruction", "constraint", "preference", "accepted"})


def _names_another(rejected: str, old_text: str) -> bool:
    """Check whether the rejection names an object absent from the earlier statement."""
    old_words = {fold(t) for t in terms(strip_speaker(old_text))}
    return any(name not in old_words for name in _values_named("x " + rejected))


def _set(conn: sqlite3.Connection, old_id: int, status: str, by: int, reason: str) -> None:
    """Change one item's standing, recording what it was (``item_changes``: a replay undoes it exactly)."""
    conn.execute("INSERT INTO item_changes(item,by,status,superseded_by,reason) SELECT id, ?, status, superseded_by, "
                 "reason FROM items WHERE id=?", (by, old_id))
    conn.execute("UPDATE items SET status=?, superseded_by=?, reason=? WHERE id=?", (status, by, reason, old_id))


def _mentions(haystack: set[str], field: str) -> bool:
    """Does a term set name any one of the things in a (possibly multi-valued) slot?"""
    return any(_contains_terms(haystack, part) for part in values_of(field))


OWNERSHIP = _Lazy(r"\b(?:owns?|runs?|leads?|handles?|maintains?|is responsible for|are responsible for|"
                       r"in charge of|looks? after|takes? care of)\b", re.I)
_FIRST_PERSON = _Lazy(r"\b(?:i|i'm|i'd|i've|i'll|me|my|mine)\b", re.I)
_HOLDER = _Lazy(r"^([A-ZÅÄÖ][a-zåäöéü]+)\s+(?:prefers?|likes?|dislikes?|hates?|loves?|wants?|would rather|'d rather|"
                     r"needs?)\b")


def _holder(text: str) -> str:
    """Whose preference a sentence states: a named person at its start, or the speaker."""
    s = strip_speaker(text).strip()
    match = _HOLDER.match(s)
    if match and match.group(1) not in _PERSON_STOP:
        return match.group(1).casefold()
    return "i" if _FIRST_PERSON.search(s) else ""


def _changed_value(item: Item, old: sqlite3.Row, change: str) -> float:
    """Score how clearly a stated change refers to an earlier value or role holder."""
    if item.additive:
        return 0.0
    if change == "takeover":
        old_text = old["text"]
        if not OWNERSHIP.search(strip_speaker(old_text)):
            return 0.0
        return float(len(shared_related(anchor_terms(item.text), anchor_terms(old_text))))
    if change not in ("explicit", "reversal", "discourse", "temporal"):
        return 0.0
    return _value_change(item, old, named=True)


@memo(maxsize=16384)
def _estimate(text: str) -> bool:
    """Does a person's sentence give an estimate or expectation of a value ("we're expecting 120 guests")?"""
    return bool(ESTIMATE.search(strip_speaker(text)))


_CODE = _Lazy(r"(?<![\w-])(?:[A-Za-z]{0,6}\d+[A-Za-z]+|[A-Za-z]+\d+[A-Za-z\d]*|[a-z]+_[a-z\d_]+|"
              r"[A-Z][\w]*-[\w-]+|[A-Z][a-z]+[A-Z][A-Za-z]*|[a-z]+[A-Z][A-Za-z]*|[A-ZÅÄÖ]{2,6})(?![\w-])")
# 4C, shop_ci, ClickHouse, SEK. Capitals that are not a thing's name:
_NOT_CODES = frozenset({"ok", "fyi", "tbd", "asap", "ps", "am", "pm", "utc", "cet", "gmt", "ii", "iii", "todo"})


@memo(maxsize=16384)
def _values_named(text: str) -> frozenset[str]:
    """Extract named values and codes without an explicit type."""
    body = strip_speaker(text)
    return frozenset(_names(body) | {c.casefold() for c in _CODE.findall(body)} - _NOT_CODES)


_VERB_LIKE = _Lazy(r"^(?:is|are|was|were|be|been|has|have|had|got|gets|will|would|can|could|should|must|may|might|"
                   r"do|does|did|goes|went|go|comes|came|runs|ran|lives|starts|takes|took|moves|moving|leaves|left|"
                   r"[a-z]+ed|[a-z]+'(?:s|re|ll|ve|d|m))$", re.I)


@memo(maxsize=16384)
def _subject_names(text: str) -> frozenset[str]:
    """Return names in the subject before the first verb."""
    body = _LEAD_TIME.sub("", _NP_LEAD.sub("", strip_speaker(text).strip()), count=1)
    if _IMPERATIVE_START.match(body):
        return frozenset()  # an instruction ("Switch the default currency to SEK ...") opens with no subject
    words = []
    for raw in body.split():
        word = raw.strip(".,;:!?()\"'“”")
        if not word or _VERB_LIKE.match(word):
            break
        words.append(word)
    return _values_named(" ".join(["x"] + words))  # "x": the phrase's first word may itself be a name


_HOLDER_FIRST = _Lazy(r"^([A-ZÅÄÖ][a-zåäöéü]+)\s+(?:(?:is|are|will be|becomes?)\s+(?:now\s+)?(?:the|our|my|your|"
                      r"their|a|an)\s+\w|(?:handles?|owns?|runs?|leads?)\b)")


@memo(maxsize=16384)
def _new_names(new: str, old: str) -> frozenset[str]:
    """Find new values, ignoring names that only identify the subject."""
    fresh = set(_values_named(new) - _values_named(old) - _subject_names(new))
    holder = _HOLDER_FIRST.match(_NP_LEAD.sub("", strip_speaker(new).strip()))
    if holder and holder.group(1) not in _PERSON_STOP:
        fresh.add(holder.group(1).casefold())
    old_words = {fold(t) for t in terms(strip_speaker(old))}
    return frozenset(name for name in fresh if name not in old_words)


def _new_name(new: str, old: str) -> bool:
    return bool(_new_names(new, old))


def _value_change(item: Item, old: sqlite3.Row, *, named: bool = False, lead: bool = False) -> float:
    """Score conflicting typed values for the same subject.

    Explicit changes may introduce a new name or code. Without a change cue,
    require both sentences to start with the same subject."""
    old_text = old["text"]
    typed = bool(typed_values(item.text)) and value_conflict(item.text, old_text)
    holder = False
    if not typed and not (named and _new_name(item.said or item.text, old_text)):
        holder = named and _new_holder(item.text, old_text)
        if not holder:
            return 0.0  # the cheap tests first: most candidates state no other value
    anchors = anchor_terms(item.text) | (anchor_terms(item.context) if item.context else set())
    shared = shared_related(anchors - UNIT_WORDS, anchor_terms(old_text) - UNIT_WORDS)
    if not shared:
        return 0.0
    if not holder and (different_things(item.text, old_text) if typed else
                       different_qualifiers(item.text, old_text)):
        return 0.0
    if item.subject and not _names_subject(item.subject, old_text + " " + (old["subject"] or "")) and not (
            named and {fold(t) for t in terms(item.subject)} <= _new_names(item.said or item.text, old_text)):
        return 0.0
    if lead:
        if not _same_lead(item.text, old_text):
            return 0.0
        # Said without any word of change by sentences that open with no thing ("We open at 9 on Mondays" / "We
        # open at 10 on Saturdays"), a line that differs from the earlier one in every kind of value both give,
        # and they give two or more, is another entry of a list: the same thing stated with another value
        # differs in one. (A named thing has one state: "The flight leaves at 11:45 on June 6" after "The flight
        # leaves at 10:20 on June 5" is the flight, rebooked.)
        mine, theirs = set(typed_values(item.text)), set(typed_values(old_text))
        if not mine & theirs and len({kind for kind, _ in mine} & {kind for kind, _ in theirs}) >= 2 and \
                not things(item.text, item.subject).opens and not things(old_text, old["subject"] or "").opens:
            return 0.0
    return float(len(shared))


def _new_holder(new: str, old: str) -> bool:
    """Check whether a different holder now has the same subject and typed values."""
    mine, theirs = things(new), things(old)
    if len(mine.opens) != 1 or len(theirs.opens) != 1 or not _own(mine.opens, old) or not _own(theirs.opens, new) or \
            not mine.standing or not theirs.standing:
        return False
    for text, found in ((new, mine), (old, theirs)):
        first = re.match(r"[^\W_]+", strip_speaker(text).strip())
        if first is None or not first.group()[0].isupper() or stem(fold(first.group())) not in found.opens:
            return False  # ("The warehouse ...": it opens with a thing, not with a name)
    if not any(_identifying(phrase) for phrase in mine.phrases if phrase != mine.opens):
        return False
    a, b = anchor_terms(new) - UNIT_WORDS - mine.opens, anchor_terms(old) - UNIT_WORDS - theirs.opens
    return bool(a) and len(shared_related(a, b)) == len(a) == len(b) and \
        set(typed_values(new)) == set(typed_values(old))


_LEAD_TIME = _Lazy(r"^(?:from|since|starting|as of|after|for|this|next|on)\b[^,]{0,40}?(?:,\s*|\s+)"
                   r"(?=(?:the|our|my|your|their|his|her)\s)", re.I)


def _same_lead(new: str, old: str) -> bool:
    """Do two sentences open with the same thing (a leading time phrase aside: "From Monday the office ...")?"""
    core = _LEAD_UNIT.sub("", _LEAD_TIME.sub("", strip_speaker(new).strip(), count=1), count=1)
    head_a, mods_a = topic_phrase(core)
    head_b, mods_b = topic_phrase(strip_speaker(old))
    if head_a and head_b:
        # Both open with a thing: the same one, with the same qualifiers ("the return flight" is not "the outbound
        # flight", nor plainly "the flight").
        return related(head_a, head_b) and shared_related(set(mods_a), set(mods_b)) == set(mods_a) and \
            shared_related(set(mods_b), set(mods_a)) == set(mods_b)
    # Only one does ("We've shifted the weekly sync to Tuesdays" after "Our weekly sync is on Mondays"; "This term
    # school starts at 8:30" after "The kids' school starts at 8:10"): the same thing when every subject word of
    # one sentence is named in the other. A sentence about a sibling ("Staging deploys need one approval" beside
    # "Production deploys need two") has a word of its own on each side.
    mine, theirs = things(new), things(old)
    if mine.opens and theirs.opens and _cannot_be_one(mine.opens, new, theirs.opens, old):
        return False
    a, b = anchor_terms(core) - UNIT_WORDS, anchor_terms(old) - UNIT_WORDS
    return bool(a and b) and (_names_all(frozenset(b), core) or _names_all(frozenset(a), strip_speaker(old)))


@memo(maxsize=16384)
def _names_all(wanted: frozenset[str], text: str) -> bool:
    """Does ``text`` name every one of these subject words, in any of their forms, and not as the start of a
    longer name ("standup" in "Standup notes are due by 10:00" is another thing: its notes)?"""
    tokens = re.findall(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", text)
    forms = [stem(_possessive_free(fold(t))) if t[0].isalnum() else "" for t in tokens]
    end = -1
    for want in wanted:
        found = next((i for i, form in enumerate(forms) if form and related(want, form)), None)
        if found is None:
            return False
        end = max(end, found)
    after = tokens[end + 1] if end + 1 < len(tokens) else ""
    return not after or not after[0].isalpha() or fold(after) in STOPWORDS or bool(_NP_STOP.match(after))


def _names_subject(subject: str, text: str, *, whole: bool = False) -> bool:
    """Check for any matching subject term, or every term when whole is set."""
    def words(phrase: str) -> set[str]:
        return {stem(t) for t in terms(phrase)} - GENERIC - CUE_WORDS - ATTRIBUTE_NOUNS

    wanted = words(re.split(r"\s+with\s+", subject, maxsplit=1, flags=re.I)[0]) or words(subject)
    if not wanted:
        return True  # only attribute words ("the time", "the date"): nothing to require
    found = {stem(t) for t in terms(text)}
    if whole:
        return all(any(related(want, have) for have in found) for want in wanted)
    return bool(shared_related(wanted, found))


_CHOICE_VERB = r"(?:use|go with|going with|pick|choose|take|try|adopt|stick with|switch to|go for|opt for)"
_CHOICE = _Lazy(r"\b" + _CHOICE_VERB + r"\b", re.I)
_BARE_CHOICE = _Lazy(r"^(?:(?:let'?s|we'?ll|we will|we should|i'?ll|i will|please|just|then)\s+)*" + _CHOICE_VERB +
                     r"\s+(?P<rest>.*)$", re.I)
_CHOICE_SCOPE = _Lazy(r"\b(?:for|in|on|across)\s+\w", re.I)


def names_a_thing(found: Things) -> bool:
    """Does a sentence say which thing it is about: a phrase with a word of its own ("the report", not "the last
    7 days" or "the price"), or the one acting on a thing left unnamed?"""
    return bool(found.agent) or any(_identifying(phrase) for phrase in found.phrases)


def _about(conn: sqlite3.Connection, row: sqlite3.Row) -> tuple[str, str]:
    """The (words, slot subject) from which the thing of an earlier item is read: its own; for a go-ahead, those
    of what it accepted; for a line that names no thing ("It leaves at 9:45 now"), those of the line it changed,
    which is what it is about."""
    text = row["value"] if row["kind"] == "accepted" and row["value"] else row["text"]
    subject = row["subject"] or ""
    for _ in range(4):
        if names_a_thing(things(text, subject)):
            break
        # A later clause of a sentence ("... and covers the last 7 days") is about what the sentence opens with;
        # a line that opens with "it" is about what it changed.
        earlier = conn.execute(
            "SELECT id, event, line, start, text, subject FROM items WHERE event=? AND line=? AND start < ? AND "
            "authority IN ('user','user-reply') ORDER BY start LIMIT 1", (row["event"], row["line"], row["start"])
        ).fetchone() or conn.execute(
            "SELECT id, event, line, start, text, subject FROM items WHERE superseded_by=? AND authority IN "
            "('user','user-reply') ORDER BY id LIMIT 1", (row["id"],)).fetchone()
        if earlier is None:
            break
        row, text, subject = earlier, earlier["text"], earlier["subject"] or ""
    return text, subject


def _told(item: Item) -> str:
    """The words a new item is read from for the thing it names: a go-ahead is about what it accepted; a clause
    that names no thing itself ("..., it's 499 a month now") is read with the rest of its sentence."""
    told = item.value if item.kind == "accepted" and item.value else item.text
    if item.context and not names_a_thing(things(told, item.subject)):
        return item.context
    return told


def _another_thing(item: Item, about: tuple[str, str]) -> bool:
    """Is an earlier item about another thing than this one, as far as the words establish it (``told_apart``)?"""
    return told_apart(_told(item), item.subject, about[0], about[1])


def _only_what_is_said(item: Item, old: sqlite3.Row, about: tuple[str, str]) -> bool:
    """Does a line that names its thing share with an earlier line nothing but a verb ("The tram leaves at 8:05
    now" after "It leaves at 9:45 now", which was said of the ferry)? What is said of a thing is no name for it:
    such a line changes nothing there. (A line that names no thing is another matter: it goes to what it fits,
    see ``_settled``.)"""
    told = _told(item)
    mine = things(told, item.subject)
    if not any(_identifying(phrase) for phrase in mine.phrases):
        # It names no thing of its own. Its sentence may still mention one in passing ("We got more time for the
        # housing form, it's due June 3 now"): then it is not about a line that mentions nothing of that thing.
        passing = [phrase for phrase in things(item.context or item.text).also if _identifying(phrase)]
        if not passing or any(not _own(phrase, old["text"]) or not _own(phrase, about[0]) for phrase in passing):
            return False
    verbs = mine.verbs | things(old["text"], old["subject"] or "").verbs | things(about[0], about[1]).verbs
    anchors = anchor_terms(told) | (anchor_terms(item.context) if item.context else set())
    shared = shared_related(anchors - UNIT_WORDS, (anchor_terms(old["text"]) | anchor_terms(about[0])) - UNIT_WORDS)
    return bool(shared) and all(any(related(word, verb) for verb in verbs) for word in shared)


def _same_entry(item: Item, best: tuple[float, sqlite3.Row],
                rivals: Sequence[tuple[float, sqlite3.Row]]) -> sqlite3.Row | None:
    """Of several lines a change could replace equally well, the one it differs from least, or None.

    "From now on we open at 11 on Saturdays", where one line gives the hours of Mondays and one of Saturdays:
    to take the place of the Saturday line the change alters one value (the hour); to take the other's it would
    alter two (the hour, and the day). So where one of the equally good candidates states more of the change's
    typed values than every other, the change bears on that one: the same entry of the list."""
    mine = set(typed_values(item.text))
    top = [old for strength, old in rivals if strength == best[0]]
    if not mine or len(top) < 2:
        return None
    agreed = sorted(((len(mine & set(typed_values(old["text"]))), old) for old in top), key=lambda pair: -pair[0])
    return agreed[0][1] if agreed[0][0] > agreed[1][0] else None


def _another_entry(item: Item, best: tuple[float, sqlite3.Row], rivals: Sequence[tuple[float, sqlite3.Row]],
                   candidates: Sequence[sqlite3.Row], own_event: int | None, apart) -> bool:
    """Determine whether the new value belongs to another entry of a shared list."""
    mine = set(typed_values(item.text))
    if not mine:
        return False
    top = [old for strength, old in rivals if strength == best[0]]
    # A fully named actor and action bind this schedule. Sharing a weekday is insufficient.
    task = app.schedule(item.text)
    if task and all(app.schedule(old["text"]) == task for old in top):
        return False
    kinds = {kind for kind, _ in mine}
    if any(mine & set(typed_values(old["text"])) for old in top):
        return False
    words = anchor_terms(item.text) - UNIT_WORDS
    rival_ids = {old["id"] for _, old in rivals}
    for other in candidates:
        if other["id"] in rival_ids or other["authority"] not in USER_AUTHORITY or other["status"] != "current" or \
                other["kind"] not in CHANGEABLE or other["event"] == own_event:
            continue
        theirs = set(typed_values(other["text"]))
        # ... an entry of the same list: it fits the change as well as the lines it could replace do (a line
        # about the same thing that only happens to hold the same number is no entry: "11–15 on Saturdays").
        if mine & theirs and {kind for kind, _ in theirs} >= kinds and \
                len(shared_related(words, anchor_terms(other["text"]) - UNIT_WORDS)) >= best[0] and not apart(other):
            return True
    return False


def _settled(conn: sqlite3.Connection, item: Item, best: tuple[float, sqlite3.Row],
             rivals: Sequence[tuple[float, sqlite3.Row]], previous_user) -> sqlite3.Row | None:
    """The one earlier line a change bears on, or None where the words leave it open.

    A change that does not say what it is about ("It leaves at 7:55 now", "The airline moved us to the 09:15
    departure") is attached to the line it fits best. Where it fits two lines equally and they are about
    different things (the bus and the ferry both "leave at"), nothing in the words says which one changed, so
    neither is replaced. Two things can still settle it: the person was just speaking of one of them (their
    previous message in the conversation is what "it" stands for), or only one of them gives a value of the kind
    the change brings ("Sorry, wrong room, it's 4C" brings a code, and of two lines that mention a room one
    gives a room's code)."""
    top = [old for strength, old in rivals if strength == best[0]]
    about = [_about(conn, old) for old in top] if len(top) > 1 else []
    if not any(told_apart(*a, *b) for n, a in enumerate(about) for b in about[n + 1:]):
        return best[1]
    previous = previous_user() if callable(previous_user) else previous_user
    near = [old for old in top if previous is not None and old["event"] == previous]
    if len(near) == 1:
        return near[0]
    brought = _new_names(item.said or item.text, "")
    codes = {code.casefold() for code in _CODE.findall(strip_speaker(item.said or item.text))} - _NOT_CODES
    if brought and not value_conflict(item.text, " ".join(old["text"] for old in top)):
        # (a typed value fits every line that made the tie; a name or a code may fit one only)
        fits = [old for old in top if (bool({c.casefold() for c in _CODE.findall(strip_speaker(old["text"]))} -
                                             _NOT_CODES) if brought & codes else bool(_names(old["text"])))]
        if len(fits) == 1:
            return fits[0]
    return None


def _bare_choice(text: str) -> bool:
    """A correction that only names a new choice ("Actually, let's go with plain CSS modules, the designers want
    control"): no other thing it is for ("... for the unit tests" names one)."""
    body = DISCOURSE.sub("", strip_speaker(text).strip(), count=1).lstrip(" ,:;-")
    match = _BARE_CHOICE.match(body)
    if not match:
        return False
    rest = _SLOT_TAIL.sub("", match.group("rest"))
    return not _CHOICE_SCOPE.search(rest)


def _just_said(conn: sqlite3.Connection, earlier: Sequence[int], previous_user: int | None) -> list[sqlite3.Row]:
    """What a bare "scratch that" points at: the earlier sentences of this message, else the previous message."""
    base = ("SELECT * FROM items WHERE authority IN ('user','user-reply') AND status='current' AND kind IN "
            f"({','.join('?' * len(CHANGEABLE))}) ")
    if earlier:
        rows = conn.execute(base + f"AND id IN ({','.join('?' * len(earlier))}) ORDER BY id",
                            (*CHANGEABLE, *earlier)).fetchall()
        if rows:
            return rows
    if callable(previous_user):
        previous_user = previous_user()
    if previous_user is None:
        return []
    return conn.execute(base + "AND event=? ORDER BY id", (*CHANGEABLE, previous_user)).fetchall()


def _resolve(conn: sqlite3.Connection, item_id: int, item: Item, item_terms: set[str], ts: float, *,
             earlier: Sequence[int] = (), previous_user: int | None = None) -> None:
    deciding = item.kind in DECIDING_KINDS or (item.kind in ("statement", "done") and item.status == "current")
    change = "" if item.tentative else item.change
    # A person stating a change ("the funder pushed the deadline back", "we're inviting the vendors after all")
    # may replace an earlier item about the same thing, whatever its grammatical kind.
    changing = bool(change) and item.status == "current" and item.kind in CHANGEABLE + ("rejection",)
    can_supersede = item.kind in DECIDING_KINDS and (item.correction or item.rejected or item.subject or
                                                    item.kind in ("rejection", "decision", "correction", "accepted",
                                                                  "instruction", "constraint", "preference"))
    # A statement of a named slot ("the deploy target is Render") changes that slot's earlier value too.
    slot_statement = item.kind == "statement" and item.status == "current" and bool(item.subject and item.value)
    states_value = item.kind == "statement" and item.status == "current" and not item.tentative and \
        not item.additive and bool(typed_values(item.text))
    kinds = None if can_supersede or slot_statement or changing or states_value else \
        ("question", "proposal", "todo", "issue", "goal")
    if not deciding and item.kind != "done":
        return
    affirms = (item.kind in ("decision", "instruction", "correction", "constraint", "preference", "accepted") or
               changing and item.kind == "statement") and not NEGATION.search(item.value or strip_speaker(item.text))
    sharp_item = distinctive(strip_speaker(item.text))

    @functools.cache
    def own_event() -> int | None:  # a message's clauses never change one another's values ("scratch that" does)
        row = conn.execute("SELECT event FROM items WHERE id=?", (item_id,)).fetchone()
        return row[0] if row else None

    # A clause may name what it replaces in the rest of its sentence ("asyncpg causes pool exhaustion, so use
    # psycopg3 instead"); only the shared-word check reads it.
    context_terms = item_terms_of(item.context) if item.context and item.correction else set()
    value_terms = key_terms(item.value) if item.value else set()
    replaced = False
    best: tuple[float, sqlite3.Row] | None = None
    rivals: list[tuple[float, sqlite3.Row]] = []  # every earlier line the change could bear on, with how clearly
    abouts: dict[int, tuple[str, str]] = {}

    def about_of(old: sqlite3.Row) -> tuple[str, str]:
        found = abouts.get(old["id"])
        if found is None:
            found = abouts[old["id"]] = _about(conn, old)
        return found

    def apart(old: sqlite3.Row) -> bool:
        """Each names a thing the other does not mention ("The ferry leaves at 9:15 now" after "The bus leaves at
        7:40"; "TAP changed our booking: ..." after "SJ changed our booking: ..."): what they share is what is said
        of the things, not what they are, and no change of the one's value reaches the other. Asked only where a
        rule is about to act: most earlier lines are passed over before that."""
        return _another_thing(item, about_of(old))
    search_terms = item_terms | (item_terms_of(item.context) if item.context and changing else set())
    candidates = _candidates(conn, item_id, search_terms, ts, kinds=kinds, related=changing)
    region = app.scope(item.context or item.text)
    # A release by number addresses a prior selection in the same conversation. It can name
    # a scoped object from the assistant's list that was absent from the user's short reply.
    release = re.search(r"\btake (?:item )?#?(\d+) off hold\b", item.text, re.I)
    if release:
        from lavett.packet import named_numbers, numbered_lines
        from lavett.store import decode_blob

        number = int(release[1])
        current = conn.execute("SELECT host, session FROM events WHERE id=?", (own_event(),)).fetchone()
        matched = []
        for prior in candidates:
            if prior["authority"] not in USER_AUTHORITY or not re.match(r"^hold\b", prior["text"], re.I):
                continue
            numbers = named_numbers(prior["text"])
            if number not in numbers:
                continue
            event = conn.execute("SELECT * FROM events WHERE id=?", (prior["event"],)).fetchone()
            if not current["session"] or (event["host"], event["session"]) != tuple(current):
                continue
            parent = previous_said(conn, event, "reply")
            if parent is None or parent["role"] != "assistant":
                continue
            source = conn.execute("SELECT b.codec,b.data FROM events e JOIN blobs b ON e.blob=b.sha256 "
                                  "WHERE e.id=?", (parent["id"],)).fetchone()
            body = decode_blob(*source).decode()
            lines = numbered_lines(body)
            if number in lines:
                a, b, _ = lines[number]
                if not region or app.scope(body[a:b]) == region:
                    matched.append((prior, numbers))
        if len(matched) == 1:
            prior, numbers = matched[0]
            _set(conn, prior["id"], "current" if len(numbers) > 1 else "superseded", item_id,
                 PARTLY if len(numbers) > 1 else "corrected")
        return
    new_slot = app.assignment(item.text)

    def same_assignment(old_text: str) -> bool:
        # (two explicit assignments of one property: the property key carries the project's name, so their
        # scopes are compared without the project label word order may or may not have produced)
        old_slot = app.assignment(old_text)
        return bool(new_slot and old_slot and new_slot[0] == old_slot[0] and
                    app.env_scope(item.text) == app.env_scope(old_text))

    candidates = [old for old in candidates if (app.scope(old["text"]) == region or same_assignment(old["text"])) and
                  (old["ts"] < ts or old["event"] == own_event())]
    fallen: list[tuple[sqlite3.Row, str, str]] = []  # (the person's statement replaced, its new status, the reason)
    for old in candidates:
        old_terms = set(old["terms"].split())
        score = overlap(item_terms, old_terms)
        old_kind, old_value, old_text = old["kind"], old["value"] or "", old["text"]
        if region and old["authority"] in USER_AUTHORITY and old["event"] != own_event():
            old_slot = app.assignment(old_text)
            if new_slot and old_slot:
                if new_slot[0] == old_slot[0] and new_slot[1] != old_slot[1] and (
                        not new_slot[2] or new_slot[2].casefold() == old_slot[1].casefold()) and \
                        app.env_scope(item.text) == app.env_scope(old_text):
                    _set(conn, old["id"], "superseded", item_id, "scope-matched change")
                    replaced = True
                continue
            new_db, old_db = app.database(item.text), app.database(old_text)
            if new_db and old_db:
                if new_db != old_db and (new_db[0] == old_db[0] == "use" or new_db[1] == old_db[1]):
                    _set(conn, old["id"], "superseded", item_id, "scope-matched change")
                    replaced = True
                continue
        if old_kind == "question":
            shared = old_terms & item_terms
            if deciding and len(shared) >= 2 and len(shared) / max(1, len(old_terms)) >= 0.4 and \
                    _answers_choice(item.context or item.text, old_text):
                _set(conn, old["id"], "answered", item_id, "answered")
            continue
        if old_kind in ("todo", "issue", "goal") and item.kind == "done":
            shared = len({t for t in old_terms if t not in GENERIC} & sharp_item)
            if score >= (0.6 if old_kind == "goal" else 0.4) and shared >= 2:
                _set(conn, old["id"], "done" if old_kind != "issue" else "resolved", item_id, "completed")
            continue
        if not deciding:
            continue
        # What the earlier item put forward: its value and what it was about ("the advisory lock plan is now
        # the candidate"), or, without explicit slots, everything it says.
        old_named = (key_terms(old_value) | key_terms(old["subject"] or "")) if old_value else old_terms
        if item.judgement and old_kind in CHOICES:
            continue  # a judgement withdraws claims; a choice in force changes by a choice, a rejection or a change
        rejected_hit = any(_contains_terms(old_named, part) and not _names_another(part, old_text)
                           for part in values_of(item.rejected))
        if rejected_hit and change == "takeover" and item.subject:
            rejected_hit = bool(shared_related(anchor_terms(item.subject), anchor_terms(old_text)))
        if old_kind in ("todo", "issue", "goal"):
            if rejected_hit:
                _set(conn, old["id"], "superseded", item_id, "rejected")
            continue
        if old["authority"] not in USER_AUTHORITY and old_kind not in ("proposal", "done"):
            continue
        old_rejected = old["rejected"] or ""
        if old_kind == "rejection" and item.rejected and any(
                _mentions(key_terms(part), old_rejected or old_text) for part in values_of(item.rejected)):
            continue  # both reject the same thing: consistent, nothing to supersede
        reversal = False
        if old_kind == "rejection" and affirms and (item.kind in ("decision", "instruction", "correction", "constraint",
                                                                   "preference", "accepted") or changing):
            target = old_rejected or strip_speaker(old_text)
            if item.value:
                reversal = _mentions(value_terms, target)
            elif not AGAINST.search(strip_speaker(item.text)):
                # No explicit value: the sentence must affirm the thing, not list it as superseded or avoided.
                reversal = _mentions(item_terms, target)
        elif old_rejected and old_value and affirms and item.value and change in ("reversal", "explicit", "discourse"):
            # "Switch the client from axios to fetch", later "go back to axios": what it moved away from is chosen
            # again, so the move is undone.
            reversal = _mentions(value_terms, old_rejected) and not _mentions(value_terms, old_value)
        # Both lines give a value for the same named thing: it replaces the earlier one only when the two values
        # compete; otherwise it is another thing said about it, and no rule below may replace the earlier line.
        slotted = bool(item.subject) and bool(item.value) and bool(old_value) and \
            same_subject(item.subject, old["subject"]) and not apart(old)
        bearing = _bearing(item, old_value) if slotted else ""
        adds = bearing in ("adds", "unsure")
        # Each gives a value for a named thing, and the things differ ("the web server" / "the build server").
        other_thing = bool(item.subject) and bool(item.value) and bool(old["subject"]) and bool(old_value) and \
            not slotted
        distinct = slotted and not _contains(old_value, item.value) and not _contains(item.value, old_value) and \
            not item.additive and not item.tentative
        same_slot = distinct and bearing == "replaces"
        unsure = distinct and bearing == "unsure"  # possibly changed: it stays in force and names the later line
        reason = ""
        if rejected_hit:
            reason = "rejected"
        elif reversal:
            reason = "reversed"
        elif same_slot and item.kind in ("decision", "instruction", "statement", "constraint", "preference",
                                         "correction"):
            reason = "changed" if not item.correction else "corrected"
        elif item.correction and not item.rejected and not adds and not other_thing and score >= 0.4 and \
                old_kind != "rejection" and _content_shared(item_terms | context_terms, old_terms) and \
                (not item.subject or _names_subject(item.subject, old_text + " " + (old["subject"] or ""),
                                                    whole=True)) and not apart(old) and \
                not _only_what_is_said(item, old, about_of(old)):
            if item.value and old_value and _contains(old_value, item.value):
                continue  # the correction restates the same value
            named = {t for t in item_terms | context_terms if not t.isdigit() and t not in CUE_WORDS and
                     t not in UNIT_WORDS and t not in GENERIC}
            if named and named <= old_terms:
                # "Actually, use SQLite instead" names only its choice: an earlier line that already makes that
                # choice (SQLite, accepted for something else) agrees with it and is not what it replaces. What
                # it does replace is what was just said (below).
                continue
            reason = "corrected"
        elif item.kind == "preference" and old_kind == "preference" and change and not item.additive and \
                _holder(item.text) and _holder(item.text) == _holder(old_text) and \
                shared_related(anchor_terms(item.text), anchor_terms(old_text)):
            # "I prefer window seats", later "these days I'd rather have an aisle seat": the same person's
            # preference about the same thing, said to have changed.
            reason = "changed"
        elif old["authority"] == "assistant" and old_kind == "proposal" and score >= 0.5:
            reason = "decided-by-user"
        if reason:
            status = "superseded"
            if old_kind == "proposal":
                status = "rejected" if reason in ("rejected", "corrected") else "superseded"
            elif same_slot and reason in ("changed", "corrected") and leaves_values(item.context or item.text, old_text):
                # A new value for one part of what the earlier line says ("... in room C3 from now on" after "on
                # Thursdays at 13:00 in room B12"): the rest still holds, so it stays in force and names the change.
                status, reason = old["status"], PARTLY
            _set(conn, old["id"], status, item_id, reason)
            replaced = True
            if status == "superseded" and old["authority"] in USER_AUTHORITY and old_kind in CHANGEABLE:
                fallen.append((old, status, reason))
            if reason == "reversed":
                _fall_with(conn, old, item_id, item)
        elif unsure:
            if old["authority"] in USER_AUTHORITY and old_kind in CHANGEABLE and old["status"] == "current" and \
                    item.status == "current" and old["event"] != own_event():
                _set(conn, old["id"], old["status"], item_id, UNSURE)
                fallen.append((old, old["status"], UNSURE))
                replaced = True
        elif not adds and old["authority"] in USER_AUTHORITY and old_kind in CHANGEABLE and \
                old["status"] == "current" and (changing or item.kind in CHANGEABLE and item.status == "current") and \
                old["event"] != own_event():
            strength = _changed_value(item, old, change) if changing else 0.0
            if not strength and not item.tentative and not item.additive and typed_values(item.text):
                if _estimate(old_text):
                    # "We're expecting 120 guests", later "plan the dinner for 86 people": an estimate gives way to
                    # a stated value of the same thing, said in any words.
                    strength = _value_change(item, old)
                elif item.kind == "statement" and not change and not STILL.search(item.text) and \
                        not WISH.search(item.text):
                    # "The office opens at 8:00", later "From Monday the office opens at 7:30": the same thing
                    # stated with another value of its kind.
                    strength = _value_change(item, old, lead=True)
            if strength and not apart(old) and not own_entries(item.text, item.subject, old_text,
                                                               old["subject"] or "") and \
                    not _only_what_is_said(item, old, about_of(old)):
                rivals.append((strength, old))
                if best is None or strength > best[0]:
                    best = (strength, old)
    if not replaced and best is not None:
        entry = _same_entry(item, best, rivals)
        if entry is not None:
            best = (best[0], entry)
            rivals = [best]
        elif _another_entry(item, best, rivals, candidates, own_event(), apart):
            best = None
    chosen = _settled(conn, item, best, rivals, previous_user) if not replaced and best is not None else None
    if chosen is not None:
        told = item.text if not item.context else item.context
        old = chosen
        if bool(typed_values(told)) and leaves_values(told, old["text"]):
            # A new value of one kind where the earlier line gives others too: those still hold, so it stays in
            # force and names what changed it.
            fallen.append((old, old["status"], PARTLY))
        elif _only_now(item, change, old["text"]):
            fallen.append((old, old["status"], UNSURE))
        else:
            fallen.append((old, "superseded", "changed"))
        _set(conn, old["id"], fallen[-1][1], item_id, fallen[-1][2])
        replaced = True
    if fallen:
        # The same fact said at other times ("I checked again, it leaves at 07:40") falls with what it repeats.
        done = {row["id"] for row, _, _ in fallen}
        for other in candidates:
            if other["id"] in done or other["authority"] not in USER_AUTHORITY or other["kind"] not in CHANGEABLE or \
                    other["status"] != "current" or other["event"] == own_event():
                continue
            twin = next(((status, reason) for row, status, reason in fallen
                         if said_again(other["text"], row["text"])), None)
            if twin is not None:
                done.add(other["id"])
                _set(conn, other["id"], twin[0], item_id, twin[1])
    if not replaced and change == "discourse" and item.kind in CHANGEABLE + ("rejection",):
        # "Scratch that, put avatars in the S3 bucket instead": what was just said, when it is about the same thing
        # (a shared word) or the correction gives another value of its kind ("the 10:35 is better").
        anchors = anchor_terms(item.text)
        just = [old for old in _just_said(conn, earlier, previous_user) if old["id"] != item_id and app.scope(old["text"]) == region and
                (old["ts"] < ts or old["event"] == own_event())]
        for old in just:
            if _another_thing(item, _about(conn, old)):
                continue  # "Actually, the ferry leaves at 9:15" after "The bus leaves at 7:40": another thing
            if item.subject and item.value and old["value"] and same_subject(item.subject, old["subject"]) and \
                    _bearing(item, old["value"]) != "replaces":
                continue  # another thing said about the same named thing
            if shared_related(anchors, anchor_terms(old["text"])) or value_conflict(item.text, old["text"]):
                _set(conn, old["id"], "superseded", item_id, "corrected")
                replaced = True
        if not replaced and _bare_choice(item.text):
            # "Let's use Tailwind for the styling", then "Actually, let's go with plain CSS modules": a choice
            # that names nothing else replaces the one choice just made (two or more: which one is unclear).
            choices = [old for old in just if old["kind"] in ("decision", "instruction", "correction", "accepted")
                       and _CHOICE.search(strip_speaker(old["text"]))]
            if len(choices) == 1:
                _set(conn, choices[0]["id"], "superseded", item_id, "corrected")


def _fall_with(conn: sqlite3.Connection, rejection: sqlite3.Row, by: int, item: Item) -> None:
    """A reversed rejection takes its stated replacement with it ("Don't use A; use B instead" -> later "use A").

    The replacement is a later clause of the same sentence line that chose something else; it stays in force
    when the reversing item names it too.
    """
    item_text_terms = item_terms_of(item.text)
    for sibling in conn.execute(
            "SELECT * FROM items WHERE event=? AND line=? AND start >= ? AND id != ? AND status='current' AND "
            "kind IN ('correction','decision','instruction')", (rejection["event"], rejection["line"],
                                                                rejection["end"], rejection["id"])).fetchall():
        named = sibling["value"] or strip_speaker(sibling["text"])
        if _contains_terms(item_text_terms, named) or (sibling["value"] and _mentions(item_text_terms, sibling["value"])):
            continue
        _set(conn, sibling["id"], "superseded", by, "replacement reversed")


# What a message looks back at, by the roles the look stops at: "reply" is what a person's message answers (the
# message before it, the assistant's or their own), "said" is what the person said last ("scratch that").
LOOKS_BACK = {"reply": ("user", "assistant"), "said": ("user", "note")}
ERASED_PLACES = "erased_places"


def previous_said(conn: sqlite3.Connection, row: sqlite3.Row, look: str) -> sqlite3.Row | None:
    """The message this one looks back at in its session, if it is still there to be read.

    What a reply answers ("yes, let's do that", "scratch that") is fixed by where it was said. When the message
    it followed has been withdrawn or erased, the reply answers nothing that can be read; it is not handed to the
    message before that one, which the person was not answering. A withdrawn message is still in its session. An
    erased one is not (its session goes with it), so the places at which messages of the session were erased are
    held by an event that remains (``indexer.mark_erased_places``), and a look back across such a place finds
    nothing: for a message that was already there and for one stored later, in whatever order the messages of
    the session arrive. Messages of other sessions are never involved."""
    if not row["session"]:
        return None
    roles = LOOKS_BACK[look]
    here = conn.execute("SELECT host,key FROM events WHERE id=?", (row["id"],)).fetchone()
    if here is None:
        return None
    prev = conn.execute(f"SELECT id, key, role, state, ts FROM events WHERE host=? AND session=? AND state != 'purged' AND "
                        f"(ts < ? OR (ts = ? AND key < ?)) AND role IN ({','.join('?' * len(roles))}) "
                        "ORDER BY ts DESC, key DESC LIMIT 1",
                        (here["host"], row["session"], row["ts"], row["ts"], here["key"], *roles)).fetchone()
    if prev is None or prev["state"] != "live" or prev["ts"] == row["ts"]:
        return None
    if conn.execute("SELECT 1 FROM retracted_spans WHERE event=?", (prev["id"],)).fetchone():
        return None
    found, looking = (prev["ts"], prev["key"]), (row["ts"], here["key"])
    for held in conn.execute("SELECT meta FROM events WHERE host=? AND session=? AND instr(meta, '\"erased_places\"') > 0",
                             (here["host"], row["session"])):
        for place in (json.loads(held[0]).get(ERASED_PLACES) or {}).get(look) or ():
            if not isinstance(place[1], str) and found[0] <= place[0] <= looking[0]:
                return None  # pre-key snapshots did not preserve the position within a tie
            if found < (place[0], str(place[1])) < looking:
                return None
    return prev


def affirmative(text):
    return bool(AFFIRM.match(text)) or text.casefold() in ("ja", "ja.", "ja!")


def _accept(conn: sqlite3.Connection, event_id: int, items: list[Item], assistant_event: int) -> None:
    first = items[0]
    if not affirmative(first.text) or len(items) > 2:
        return
    proposals = conn.execute("SELECT * FROM items WHERE event=? AND kind='proposal' AND status='open' ORDER BY id",
                             (assistant_event,)).fetchall()
    if len(proposals) != 1 or len(items) != 1:
        return
    chosen = proposals[0]
    # An intervening question, an alternative, or an explicit link elsewhere defeats adjacency.
    anchor = conn.execute("SELECT parent,meta FROM events WHERE id=?", (event_id,)).fetchone()
    if anchor["parent"] is not None and anchor["parent"] != assistant_event:
        return
    key = json.loads(anchor["meta"] or "{}").get("parent_key")
    if key and not conn.execute("SELECT 1 FROM events WHERE id=? AND key=?", (assistant_event, key)).fetchone():
        return
    source = conn.execute("SELECT b.data,b.codec FROM events e JOIN blobs b ON e.blob=b.sha256 WHERE e.id=?",
                          (assistant_event,)).fetchone()
    from lavett.store import decode_blob

    tail = decode_blob(source["codec"], source["data"]).decode()[chosen["end"]:]
    if tail.strip() or re.search(r"\b(?:or|alternatively|either)\b", chosen["text"].removeprefix("Or "), re.I):
        return
    cursor = conn.execute(
        "INSERT INTO items(event,kind,authority,subject,value,rejected,text,start,end,line,status,superseded_by,reason,ts,"
        "terms) SELECT ?, 'accepted', 'user-reply', subject, ?, '', ?, ?, ?, ?, 'current', NULL, 'accepts proposal', ts, "
        "terms FROM items WHERE id=?",
        (event_id, chosen["text"], first.text, first.start, first.end, first.line, chosen["id"]))
    accepted_id = int(cursor.lastrowid)
    conn.execute("UPDATE items SET ts=(SELECT ts FROM events WHERE id=?) WHERE id=?", (event_id, accepted_id))
    conn.executemany("INSERT OR IGNORE INTO item_terms(term,item) VALUES(?,?)",
                     [(t, accepted_id) for t in chosen["terms"].split()])
    _link(conn, accepted_id, chosen["terms"].split(), "accepted")
    _set(conn, chosen["id"], "accepted", accepted_id, "accepted by user")
    accepted = Item(kind="accepted", authority="user-reply", text=first.text, start=first.start, end=first.end,
                    line=first.line, value=chosen["text"])
    accepted.context = chosen["text"]
    _resolve(conn, accepted_id, accepted, set(chosen["terms"].split()), first_ts(conn, event_id))
    if change_cue(chosen["text"]) in ("explicit", "reversal", "discourse") and not tentative_proposal(chosen["text"]):
        # "Let's do the retro on Zoom" / "Should we do it in person there instead?" / "Yes, let's do that": the
        # accepted alternative replaces the one choice the proposal answered.
        proposed = conn.execute("SELECT * FROM events WHERE id=?", (assistant_event,)).fetchone()
        asked = previous_said(conn, proposed, "said") if proposed is not None else None
        if asked is not None:
            choices = conn.execute(
                "SELECT id,text FROM items WHERE event=? AND authority IN ('user','user-reply') AND status='current' AND "
                "kind IN ('decision','instruction','correction','accepted')", (asked[0],)).fetchall()
            if len(choices) == 1:
                prior, offer = choices[0]["text"], chosen["text"]
                # A sole previous choice is not automatically the subject of this proposal.
                shared = (anchor_terms(prior) & anchor_terms(offer)) - GENERIC - CUE_WORDS
                pronoun = re.search(r"\b(?:do|hold|move|make|run) (?:it|that|this)\b", offer, re.I)
                if app.scope(prior) == app.scope(offer) and (shared or pronoun):
                    _set(conn, choices[0][0], "superseded", accepted_id, "corrected")


def tentative_proposal(text: str) -> bool:
    """A proposal that only wonders ("we might want to look at X some day") proposes no alternative."""
    return bool(re.search(r"\b(?:some ?day|eventually|at some point|later on)\b", text, re.I))


def first_ts(conn: sqlite3.Connection, event_id: int) -> float:
    row = conn.execute("SELECT ts FROM events WHERE id=?", (event_id,)).fetchone()
    return float(row[0]) if row else 0.0


ITEM_COLUMNS = "i.*, e.key, e.role, e.ts AS ets, e.path, e.session"


def newest(conn: sqlite3.Connection, kinds: Sequence[str], statuses: Sequence[str], *, where: str = "",
           params: Sequence = (), limit: int = 80, select: str = ITEM_COLUMNS) -> list[sqlite3.Row]:
    """The newest live items of these kinds and standings, (ts, id) descending.

    Each (kind, status) pair is read newest first through the ``items_kind_status_ts`` index and stops at
    ``limit``, so the cost follows ``limit``, not the length of the history; the merged result is exactly the
    first ``limit`` rows of the whole filtered list in that order. ``select`` must include ``i.id`` and ``i.ts``
    (``i.*`` does)."""
    found: list[sqlite3.Row] = []
    for kind in dict.fromkeys(kinds):
        for status in dict.fromkeys(statuses):
            found.extend(conn.execute(
                f"SELECT {select} FROM items i JOIN events e ON e.id=i.event WHERE i.kind=? AND i.status=? AND "
                f"e.state='live'{where} ORDER BY i.ts DESC, i.id DESC LIMIT ?", (kind, status, *params, limit)))
    found.sort(key=lambda r: (-r["ts"], -r["id"]))
    return found[:limit]


def conflicts(conn: sqlite3.Connection, item_ids: list[int] | None = None, *, limit: int = 400) -> list[list[sqlite3.Row]]:
    """Groups of a person's decisions in force that give one named subject different values.

    Neither replaced the other (no correction cue, different scope or wording), so both still stand: every
    serving path shows them as contested and never picks one silently.
    """
    params: list = []
    where = " AND i.authority IN ('user','user-reply') AND i.subject != '' AND i.value != ''"
    if item_ids is not None:
        if len(item_ids) < 2:
            return []
        where += f" AND i.id IN ({','.join('?' * len(item_ids))})"
        params = list(item_ids)
    rows = newest(conn, ("decision", "correction", "constraint", "preference", "instruction", "accepted"),
                  ("current", "accepted"), where=where, params=params, limit=limit,
                  select="i.id, i.subject, i.value, i.line, i.event, i.text, i.ts, i.kind, e.key")
    by_subject: dict[tuple, list[sqlite3.Row]] = {}
    for row in rows:
        by_subject.setdefault((row["subject"], app.scope(row["text"])), []).append(row)
    out = []
    for group in by_subject.values():
        distinct: list[sqlite3.Row] = []
        for row in group:
            if not any(_contains(row["value"], other["value"]) or _contains(other["value"], row["value"])
                       for other in distinct):
                distinct.append(row)
        if len(distinct) > 1:
            out.append(distinct)
    return out
