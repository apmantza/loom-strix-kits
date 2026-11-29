"""Fail-closed text rewrites of generated .loom (rules 4: a text rewrite of generated code is a contract).

A pass that finds its site by exact text skips silently when a generator change moves the shape: the package builds, and the
rewrite (a launch, a scratch, a format change) is simply missing (HRX-like static-1129/loom-audit W1 / W26). Every rewrite here
states how many sites it must change and stops the build otherwise.

  sub(text, old, new, count=1, who="")              str.replace of every OLD; OLD must occur exactly COUNT times
  resub(pattern, repl, text, count, who, flags=0)   re.subn; the match count must equal COUNT (an int), or be >= 1 when
                                                    COUNT is ANY
A count the caller cannot know in advance is derived from the input by an independent rule (e.g. every flash2 launch line,
counted with a pattern that accepts any suffix), never from the rewrite's own pattern."""
import re

ANY = "any"


class TextPassError(SystemExit):
    """A rewrite matched another number of sites than its contract states (a SystemExit: the build stops with the message)."""


def _check(n, count, who, what):
    ok = n >= 1 if count == ANY else n == count
    if not ok:
        raise TextPassError(f"TEXT PASS {who or '?'}: {what} matched {n}x, want {'>= 1' if count == ANY else count}")


def sub(text, old, new, count=1, who=""):
    _check(text.count(old), count, who, repr(old[:100]))
    return text.replace(old, new)


def resub(pattern, repl, text, count, who="", flags=0):
    out, n = re.subn(pattern, repl, text, flags=flags)
    _check(n, count, who, f"/{pattern if isinstance(pattern, str) else pattern.pattern}/"[:120])
    return out
