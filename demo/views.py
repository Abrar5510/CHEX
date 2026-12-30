"""The parts of the page that are written as HTML. Everything from the model or a document is escaped."""

from __future__ import annotations

from html import escape

from model import MAX_CHARS, Answer, Label, Summary, find_quote

CONTEXT_CHARS = 180

VERDICTS = {
    Label.GROUNDED: "It's in there",
    Label.ABSENT: "It isn't in there",
    Label.CONTRADICTS_PRIOR: "It's in there, but unusual",
}

LABELS = """
<div class="chex-note">
  <h3>What an answer looks like</h3>
  <dl>
    <dt>It's in there</dt>
    <dd>You get the answer and the passage it comes from, with the <mark>exact words</mark> marked.</dd>
    <dt>It isn't in there</dt>
    <dd>You get no guess at what such a clause would usually say.</dd>
    <dt>It's in there, but unusual</dt>
    <dd>The clause is not what contracts normally say, such as a non-compete that allows competing.</dd>
  </dl>
</div>
"""


def message(text: str) -> str:
    return f'<p class="chex-message" role="status">{escape(text)}</p>'


def _passage(document: str, spans: list[tuple[int, int]]) -> str:
    """The quoted words, marked, with a little of the document around them."""
    start = max(0, spans[0][0] - CONTEXT_CHARS)
    end = min(len(document), spans[-1][1] + CONTEXT_CHARS)
    start = document.find(" ", start, spans[0][0]) + 1 if start else 0
    if end < len(document):
        end = max(document.rfind(" ", spans[-1][1], end), spans[-1][1])
    parts, at = ["… " if start else ""], start
    for first, last in spans:
        parts += [escape(document[at:first]), f"<mark>{escape(document[first:last])}</mark>"]
        at = last
    return "".join([*parts, escape(document[at:end]), " …" if end < len(document) else ""])


def answer(result: Answer, document: str, in_columns: bool = False) -> str:
    read = document[:MAX_CHARS]
    spans = find_quote(read, result.citation)
    is_checked = result.label is Label.ABSENT or bool(spans)
    parts = [f"<h3>{VERDICTS[result.label] if is_checked else 'Not confirmed'}</h3>"]
    if result.label is not Label.ABSENT:
        if result.answer:
            parts.append(f'<p class="chex-answer">{escape(result.answer)}</p>')
        if spans:
            style = ' class="chex-columns" tabindex="0"' if in_columns else ""
            parts.append(f"<blockquote{style}>{_passage(read, spans)}</blockquote>")
        elif result.citation:
            parts.append(
                '<p class="chex-warning">The model gave a quote that is not in your document. Don\'t rely on this answer.</p>'
                f"<p>It wrote: {escape(result.citation)}</p>"
            )
        else:
            parts.append('<p class="chex-warning">The model gave no quote, so this answer could not be checked.</p>')
    if result.reasoning:
        parts.append(f'<p class="chex-why">{escape(result.reasoning)}</p>')
    if len(document) > MAX_CHARS:
        parts.append(f'<p class="chex-warning">Only the first {MAX_CHARS:,} characters were read, of {len(document):,}.</p>')
    return f'<div class="chex-result" role="status">{"".join(parts)}</div>'


def _items(name: str, items: list[str] | None) -> str:
    return f"<h4>{name}</h4><ul>{''.join(f'<li>{escape(item)}</li>' for item in items)}</ul>" if items else ""


def summaries(results: list[Summary | str], problems: list[str]) -> str:
    """One block for each statement. A text in place of a summary says why there is none."""
    parts = [f'<p class="chex-warning">{escape(problem)}</p>' for problem in problems]
    for number, result in enumerate(results, 1):
        if len(results) > 1:
            parts.append(f"<h3>Statement {number}</h3>")
        if isinstance(result, str):
            parts.append(message(result))
            continue
        figures = [("Money in", result.total_credits), ("Money out", result.total_debits), ("Largest", result.largest_transaction)]
        rows = "".join(f"<div><dt>{name}</dt><dd>{escape(value or 'Not found')}</dd></div>" for name, value in figures)
        parts.append(f"<dl>{rows}</dl>")
        parts.append(_items("Repeats", result.recurring_payments) + _items("Worth a look", result.flags))
        parts.append(f'<p class="chex-why">{escape(result.raw_reasoning)}</p>')
    parts.append('<p class="chex-why">A model worked these out. Check them against the statement before you use them.</p>')
    return f'<div class="chex-result chex-summary" role="status">{"".join(parts)}</div>'
