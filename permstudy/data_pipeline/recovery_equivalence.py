"""Bounded contextual safety holds, never correctness verdicts or approval.

Callers must supply the full problem and the unique boxed answer extracted by
their existing extractors. This module does not replace those extractors.
"""

import re
from fractions import Fraction


EQUIVALENCE_POLICY_VERSION = "contextual_equivalence_hold_v2"
_INTEGER = r"[0-9]{1,64}"
_UNSIGNED = rf"(?:{_INTEGER}(?:\.[0-9]{{1,64}})?|{_INTEGER}/{_INTEGER}|\\(?:d?frac)\{{[+-]?{_INTEGER}\}}\{{[+-]?{_INTEGER}\}})"
_SIGNED = rf"[+-]?{_UNSIGNED}"
_LABEL = re.compile(
    r"(?P<wrapped>\\(?:mathrm|textbf)\{\s*)?"
    r"(?<![A-Za-z])(?:\((?P<paren>[A-Z])\)|(?P<plain>[A-Z])[).])"
)


def _answer(value):
    if len(value) > 512:
        return None
    value = value.strip()
    if value.startswith(r"\boxed{") and value.endswith("}"):
        value = value[7:-1].strip()
    # Extra or malformed wrappers cannot be parsed by any literal grammar.
    return value


def _number(value):
    if not re.fullmatch(_SIGNED, value):
        return None
    match = re.fullmatch(r"([+-]?)\\d?frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}", value)
    try:
        if match:
            return (-1 if match[1] == "-" else 1) * Fraction(
                int(match[2]), int(match[3])
            )
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def _compact(value):
    return re.sub(r"\s+", "", value)


def _option_hold(problem, gold, candidate):
    styled_letter = re.fullmatch(r"\\text\{\s*([A-Z])\s*\}", candidate)
    if styled_letter:
        candidate = styled_letter[1]
    if not re.fullmatch(r"[A-Z]", candidate):
        return False
    numeric_gold = _number(_compact(gold))
    if numeric_gold is None:
        return False
    labels = list(_LABEL.finditer(problem))
    letters = [match["paren"] or match["plain"] for match in labels]
    # Require one contiguous, ordered set starting at A; duplicates are unsafe.
    if len(letters) < 2 or letters != list(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(letters)]
    ):
        return False
    values = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(problem)
        segment = problem[label.end() : end]
        segment = re.sub(r"\\(?:qquad|quad)|\\[ ,;!]|\$", "", segment).strip()
        if label["wrapped"]:
            if segment.startswith("}"):
                segment = segment[1:]
            elif segment.endswith("}"):
                segment = segment[:-1]
            else:
                return False
        if not segment.strip():
            return False
        if letters[index] == candidate:
            number = _number(_compact(segment))
            if number is None:
                return False
            values[candidate] = number
    return candidate in values and values[candidate] == numeric_gold


def _complex(value):
    value = _compact(value)
    # Anchored real + imaginary literal, or a pure imaginary literal.
    match = re.fullmatch(
        rf"(?P<real>{_SIGNED})(?P<sign>[+-])(?P<imag>{_UNSIGNED})?i", value
    )
    if match:
        real = _number(match["real"])
        imag = _number(match["imag"]) if match["imag"] else Fraction(1)
        if real is not None and imag is not None:
            return real, imag * (-1 if match["sign"] == "-" else 1)
        return None
    match = re.fullmatch(rf"(?P<sign>[+-]?)(?P<imag>{_UNSIGNED})?i", value)
    if match:
        imag = _number(match["imag"]) if match["imag"] else Fraction(1)
        if imag is not None:
            return Fraction(0), imag * (-1 if match["sign"] == "-" else 1)
    return None


def _point(value):
    value = _compact(value)
    pair = re.fullmatch(rf"\(({_SIGNED}),({_SIGNED})\)", value)
    if pair:
        kind = "pair"
        components = pair.groups()
    else:
        column = re.fullmatch(
            rf"\\begin\{{(pmatrix|bmatrix)\}}({_SIGNED})\\\\({_SIGNED})\\end\{{\1\}}",
            value,
        )
        if not column:
            return None
        kind = "column"
        components = column[2], column[3]
    numbers = tuple(_number(component) for component in components)
    return (kind, numbers) if all(number is not None for number in numbers) else None


def equivalence_hold(problem: str, gold_boxed: str, candidate_boxed: str) -> str | None:
    """Return a safety-hold reason for a supported contextual representation.

    A reason must never relabel an answer CORRECT or authorize human approval.
    Unknown, ambiguous, unsupported, or oversized inputs yield no reason.
    """
    if not all(
        isinstance(value, str) for value in (problem, gold_boxed, candidate_boxed)
    ):
        raise TypeError("problem and boxed answers must be strings")
    if len(problem) > 65536:
        return None
    gold, candidate = _answer(gold_boxed), _answer(candidate_boxed)
    if gold is None or candidate is None:
        return None
    if _option_hold(problem, gold, candidate):
        return "option_value_equivalence_hold"
    context = problem.lower()
    complex_context = bool(re.search(r"\bcomplex\b|\bimaginary unit\b", context))
    form_context = context.replace("$", "")
    complex_context = complex_context or (
        bool(re.search(r"\bform\s+a\s*\+\s*b\s*i\b", form_context))
        and bool(
            re.search(
                r"\ba\s+and\s+b\s+are\s+(?:both\s+)?real\s+numbers\b", form_context
            )
        )
    )
    if complex_context and not re.search(r"\bi\s+(?:is|be)\s+(?:a\s+)?real\b", context):
        left, right = _complex(gold), _complex(candidate)
        if left is not None and left == right:
            return "complex_literal_equivalence_hold"
    planar_context = bool(
        re.search(r"\b(?:plane|planar|2d|two-dimensional)\b", context)
    )
    if not planar_context and re.search(r"\bparametrized\b|\bparameterized\b", context):
        planar_context = bool(
            re.search(
                rf"\\begin\{{(pmatrix|bmatrix)\}}{_SIGNED}\\\\{_SIGNED}\\end\{{\1\}}",
                _compact(problem),
            )
        )
    point_context = (
        bool(re.search(r"\bpoint\b|\bcoordinates\b", context))
        and bool(re.search(r"\bintersection\b|\bintersect\b", context))
        and bool(re.search(r"\blines\b", context))
        and planar_context
        and not re.search(
            r"\b(?:matrix|matrices|space|3d|three dimensions|three-dimensional)\b",
            context,
        )
    )
    if point_context:
        left, right = _point(gold), _point(candidate)
        if left and right and left[0] != right[0] and left[1] == right[1]:
            return "point_column_equivalence_hold"
    return None
