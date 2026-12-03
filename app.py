import os
import traceback

import gradio as gr

from paraphraser import paraphrase
from humanizer import humanize
from plagiarism import check_plagiarism
from web_plagiarism import web_check
from detector import detect_ai


def safe(call, *args):
    try:
        return call(*args)
    except Exception as exc:
        message = f"Error: {exc}"
        print(message)
        traceback.print_exc()
        return message


def paraphrase_ui(text, tone, strength):
    try:
        return paraphrase(text, tone, strength)
    except Exception as exc:
        return f"Error: {exc}"


def humanize_ui(text, intensity):
    try:
        rewritten = humanize(text, intensity)
        try:
            score = detect_ai(rewritten)
        except Exception as exc:
            score = {"Detector status": f"Unavailable: {exc}"}
        return rewritten, score
    except Exception as exc:
        return f"Error: {exc}", {}


def document_check_ui(text, files):
    try:
        paths = [file.name for file in (files or [])]
        summary, matches = check_plagiarism(text, paths)
        return summary, matches
    except Exception as exc:
        return f"Error: {exc}", []


def web_check_ui(text, result_count):
    try:
        summary, matches = web_check(text, int(result_count))
        return summary, matches
    except Exception as exc:
        return f"Error: {exc}", []


def detector_ui(text):
    try:
        return detect_ai(text)
    except Exception as exc:
        return {"Error": str(exc)}


with gr.Blocks(title="AI Writing Tools") as demo:
    gr.Markdown("# AI Writing Tools\nParaphrase, improve writing style, compare documents, and check the web.")

    with gr.Tab("Paraphraser"):
        p_input = gr.Textbox(label="Text", lines=10)
        with gr.Row():
            p_tone = gr.Dropdown(["Natural", "Formal", "Academic", "Friendly", "Concise"], value="Natural")
            p_strength = gr.Dropdown(["Light", "Medium", "Strong"], value="Medium")
        p_button = gr.Button("Paraphrase", variant="primary")
        p_output = gr.Textbox(label="Paraphrased text", lines=10)
        p_button.click(paraphrase_ui, [p_input, p_tone, p_strength], p_output)

    with gr.Tab("AI Humanizer"):
        h_input = gr.Textbox(label="Text", lines=10)
        h_intensity = gr.Dropdown(["Light", "Medium", "Strong"], value="Medium")
        h_button = gr.Button("Rewrite naturally", variant="primary")
        h_output = gr.Textbox(label="Improved text", lines=10)
        h_score = gr.JSON(label="AI detector score")
        h_button.click(humanize_ui, [h_input, h_intensity], [h_output, h_score])

    with gr.Tab("Plagiarism — Documents"):
        d_input = gr.Textbox(label="Text to check", lines=8)
        d_files = gr.File(label="Reference documents", file_count="multiple", file_types=[".txt", ".md", ".pdf", ".docx", ".csv"])
        d_button = gr.Button("Check documents", variant="primary")
        d_summary = gr.Textbox(label="Summary", lines=3)
        d_matches = gr.Dataframe(headers=["Source text", "Reference text", "Similarity", "Document"], wrap=True)
        d_button.click(document_check_ui, [d_input, d_files], [d_summary, d_matches])

    with gr.Tab("Plagiarism — Web"):
        w_input = gr.Textbox(label="Text to check", lines=8)
        w_count = gr.Slider(1, 10, value=5, step=1, label="Candidate pages")
        w_button = gr.Button("Check the web", variant="primary")
        w_summary = gr.Textbox(label="Summary", lines=3)
        w_matches = gr.Dataframe(headers=["Source text", "Candidate text", "Similarity", "URL"], wrap=True)
        w_button.click(web_check_ui, [w_input, w_count], [w_summary, w_matches])

    with gr.Tab("AI Detector"):
        ad_input = gr.Textbox(label="Text", lines=10)
        ad_button = gr.Button("Analyze", variant="primary")
        ad_output = gr.JSON(label="Detector result")
        ad_button.click(detector_ui, ad_input, ad_output)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
