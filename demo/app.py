"""CHEX demo: ask a contract or a bank statement a question, and see the words the answer rests on.

Run `python demo/app.py`. The model is reached through MLX_SERVER_URL.
"""

from __future__ import annotations

import base64
import csv
import tempfile
from pathlib import Path

import gradio as gr

import documents
import model
import views

HERE = Path(__file__).parent
MAX_STATEMENTS = 6
CONTRACTS = [
    ("Software licence", "software_license.txt", "What is the limitation of liability in this agreement?"),
    ("NDA", "nda.txt", "Does this agreement include a non-compete clause?"),
    ("Service agreement", "service_agreement.txt", "Does this contract include a termination for convenience clause?"),
]


def ask_contract(contract: str, question: str) -> str:
    if not contract.strip():
        return views.message("Paste a contract first, or open one of the samples.")
    if not question.strip():
        return views.message("Type a question about the contract.")
    try:
        return views.answer(model.ask_contract(contract, question.strip()), contract)
    except model.ModelError as error:
        return views.message(str(error))


def ask_statement(pasted: str, files: list[str] | None, password: str, question: str) -> str:
    texts, problems = documents.read(pasted, files, password)
    if not texts:
        return views.message(" ".join(problems) or "Paste a statement or add a file first.")
    if not question.strip():
        return views.message("Type a question about the statement.")
    text = "\n\n".join(texts)
    try:
        return views.answer(model.ask_statement(text, question.strip()), text, in_columns=True)
    except model.ModelError as error:
        return views.message(str(error))


def _cell(value: str | None) -> str:
    """Spreadsheets run a cell that starts like a formula, and these texts come from uploaded files."""
    text = value or ""
    return f"'{text}" if text[:1] in ("=", "@", "\t") else text


def write_csv(results: list[model.Summary | str]) -> str:
    path = Path(tempfile.mkdtemp(prefix="chex_")) / "statement-summary.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Statement", "Money in", "Money out", "Largest", "Repeats", "Worth a look", "Notes"])
        for number, result in enumerate(results, 1):
            if isinstance(result, str):
                writer.writerow([number, "", "", "", "", "", result])
                continue
            repeats, flags = (" | ".join(items or []) for items in (result.recurring_payments, result.flags))
            cells = [result.total_credits, result.total_debits, result.largest_transaction, repeats, flags, result.raw_reasoning]
            writer.writerow([number, *map(_cell, cells)])
    return str(path)


def summarise(pasted: str, files: list[str] | None, password: str):
    texts, problems = documents.read(pasted, files, password)
    if not texts:
        return views.message(" ".join(problems) or "Paste a statement or add a file first."), gr.update(visible=False)
    if len(texts) > MAX_STATEMENTS:
        problems.append(f"Only the first {MAX_STATEMENTS} of {len(texts)} statements were read.")
    results: list[model.Summary | str] = []
    for number, text in enumerate(texts[:MAX_STATEMENTS], 1):
        if len(text) > model.MAX_CHARS:
            problems.append(f"Only the first {model.MAX_CHARS:,} characters of statement {number} were read, so its totals are too low.")
        try:
            results.append(model.summarise(text))
        except model.ModelError as error:
            results.append(str(error))
    if all(isinstance(result, str) for result in results):
        return views.message(" ".join([*problems, results[0]])), gr.update(visible=False)
    return views.summaries(results, problems), gr.update(value=write_csv(results), visible=True)


def theme() -> gr.themes.Base:
    ink, paper, page = "#17202b", "#fcfdfe", "#e9edf1"
    marker, marker_hover = "#ffe14d", "#f5d32e"
    both = {
        "button_primary_background_fill": marker, "button_primary_background_fill_hover": marker_hover,
        "button_primary_text_color": ink, "button_primary_border_color": marker,
    }
    light = {
        "body_background_fill": page, "body_text_color": ink, "body_text_color_subdued": "#4d5967",
        "block_background_fill": paper, "block_label_background_fill": paper, "block_label_text_color": ink,
        "block_title_text_color": ink, "input_background_fill": paper, "input_border_color": "#7d8996",
        "input_border_color_focus": ink, "input_placeholder_color": "#5c6875", "border_color_primary": "#c3ccd5",
        "button_secondary_background_fill": page, "button_secondary_background_fill_hover": "#d9e0e7",
        "button_secondary_text_color": ink, "button_secondary_border_color": "#7d8996", "color_accent": ink,
        "background_fill_primary": page, "background_fill_secondary": paper,
    }
    dark = {
        "body_background_fill": "#12171d", "body_text_color": "#e8edf2", "body_text_color_subdued": "#a7b2be",
        "block_background_fill": "#1b222a", "block_label_background_fill": "#1b222a", "block_label_text_color": "#e8edf2",
        "block_title_text_color": "#e8edf2", "input_background_fill": "#1b222a", "input_border_color": "#6c7885",
        "input_border_color_focus": "#e8edf2", "input_placeholder_color": "#98a4b0", "border_color_primary": "#36414d",
        "button_secondary_background_fill": "#12171d", "button_secondary_background_fill_hover": "#28323c",
        "button_secondary_text_color": "#e8edf2", "button_secondary_border_color": "#6c7885",
        "background_fill_primary": "#12171d", "background_fill_secondary": "#1b222a",
    }
    return gr.themes.Base(
        font=["Schibsted Grotesk", "system-ui", "sans-serif"], text_size=gr.themes.sizes.text_lg, radius_size=gr.themes.sizes.radius_md,
    ).set(
        block_border_width="0px", block_shadow="none", block_padding="0px", block_title_text_weight="600",
        input_shadow="none", input_shadow_focus="none", input_border_width="1px",
        button_primary_shadow="none", button_secondary_shadow="none", button_border_width="1px",
        **both, **light, **{f"{name}_dark": value for name, value in {**both, **dark}.items()},
    )


def css() -> str:
    font = base64.b64encode((HERE / "fonts/schibsted-grotesk.woff2").read_bytes()).decode()
    face = f"font-family:'Schibsted Grotesk';font-weight:400 900;font-display:swap;src:url(data:font/woff2;base64,{font}) format('woff2')"
    return f"@font-face{{{face}}}\n{(HERE / 'style.css').read_text()}"


# Uploads are private papers, so they are deleted after an hour.
with gr.Blocks(title="CHEX: answers with the quote", delete_cache=(600, 3600)) as demo:
    gr.HTML(
        "<h1>CHEX</h1><p class='chex-lead'>Ask a contract or a bank statement a question. Each answer comes with the "
        "words it rests on, and CHEX checks that they are really in your document.</p>"
    )

    with gr.Tab("Contract"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                contract = gr.Textbox(label="Contract", placeholder="Paste the text here", lines=20, max_lines=20, elem_classes="chex-document")
                with gr.Row():
                    samples = [(gr.Button(name, size="sm", min_width=90), file, question) for name, file, question in CONTRACTS]
            with gr.Column(scale=4):
                contract_question = gr.Textbox(label="Question", placeholder="How long does it last?")
                contract_ask = gr.Button("Ask", variant="primary")
                contract_answer = gr.HTML(views.LABELS)

    with gr.Tab("Bank statement"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                statement = gr.Textbox(
                    label="Statement", lines=14, max_lines=14, elem_classes="chex-columns",
                    placeholder="Paste the text here. Put a line with only --- between two statements.",
                )
                statement_sample = gr.Button("Sample statement", size="sm")
                files = gr.File(label="PDF, CSV, Excel, OFX, QFX or text files", file_types=documents.FILE_TYPES, file_count="multiple", height=190)
                password = gr.Textbox(label="PDF password, if it has one", type="password")
            with gr.Column(scale=4):
                statement_question = gr.Textbox(label="Question", placeholder="What was the largest payment?")
                with gr.Row():
                    statement_ask = gr.Button("Ask", variant="primary")
                    statement_summarise = gr.Button("Summarise it")
                statement_answer = gr.HTML()
                download = gr.DownloadButton("Download as CSV", visible=False)

    for button, file, question in samples:
        text = (HERE / "sample_contracts" / file).read_text(encoding="utf-8")
        button.click(lambda text=text, question=question: (text, question, views.LABELS), None, [contract, contract_question, contract_answer])
    statement_sample.click(lambda: (HERE / "sample_statements/sample_statement.txt").read_text(encoding="utf-8"), None, statement)

    gr.on([contract_ask.click, contract_question.submit], ask_contract, [contract, contract_question], contract_answer)
    source = [statement, files, password]
    gr.on([statement_ask.click, statement_question.submit], ask_statement, [*source, statement_question], statement_answer).then(
        lambda: gr.update(visible=False), None, download
    )
    statement_summarise.click(summarise, source, [statement_answer, download])


if __name__ == "__main__":
    demo.launch(theme=theme(), css=css(), ssr_mode=False)
