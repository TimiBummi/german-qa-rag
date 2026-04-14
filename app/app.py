"""
Gradio demo for the German QA RAG system.

Loads the fine-tuned Mistral model and ChromaDB index, then serves a
chat interface where users can ask questions in German. Retrieved
passages are shown alongside the answer for transparency.

Usage:
    python app/app.py --adapter path/to/adapter --db-path ./chroma_db
    python app/app.py --base-only --db-path ./chroma_db   # no fine-tune
"""

import argparse
import sys
from pathlib import Path

import gradio as gr
from sentence_transformers import SentenceTransformer
import chromadb

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.load_model import load_model, generate

EMBED_MODEL     = "paraphrase-multilingual-mpnet-base-v2"
COLLECTION_NAME = "germanquad"
TOP_K           = 3


def build_ui(model, tokenizer, collection, embed_model):

    def answer(question: str) -> tuple[str, str]:
        if not question.strip():
            return "", ""

        # Retrieve top-k passages
        query_vec = embed_model.encode([question]).tolist()
        results   = collection.query(query_embeddings=query_vec, n_results=TOP_K)

        passages  = results["documents"][0]
        titles    = [m.get("title", "") for m in results["metadatas"][0]]
        context   = "\n\n".join(passages)

        # Generate answer
        response  = generate(model, tokenizer, question=question, context=context)

        # Format sources for display
        sources = "\n\n".join(
            f"**[{i+1}] {title}**\n{passage[:300]}..."
            for i, (title, passage) in enumerate(zip(titles, passages))
        )

        return response, sources

    with gr.Blocks(title="German QA — Fine-tuned Mistral + RAG") as demo:
        gr.Markdown("## German QA System\nFine-tuned Mistral-7B + RAG over GermanQuad passages")

        with gr.Row():
            with gr.Column(scale=3):
                question_box = gr.Textbox(
                    label="Frage (German)",
                    placeholder="z.B. Wann wurde die Berliner Mauer gebaut?",
                    lines=2,
                )
                submit_btn = gr.Button("Antworten", variant="primary")
                answer_box = gr.Textbox(label="Antwort", lines=4, interactive=False)

            with gr.Column(scale=2):
                sources_box = gr.Markdown(label="Abgerufene Quellen")

        submit_btn.click(fn=answer, inputs=question_box, outputs=[answer_box, sources_box])
        question_box.submit(fn=answer, inputs=question_box, outputs=[answer_box, sources_box])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Run German QA Gradio demo")
    parser.add_argument("--adapter",   default=None, help="Path to LoRA adapter directory")
    parser.add_argument("--base-only", action="store_true", help="Use base model without adapter")
    parser.add_argument("--db-path",   default="./chroma_db", help="ChromaDB directory")
    parser.add_argument("--share",     action="store_true",   help="Create public HF Spaces link")
    args = parser.parse_args()

    adapter = None if args.base_only else args.adapter

    print("Loading embedding model ...")
    embed_model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to ChromaDB ...")
    client     = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_collection(COLLECTION_NAME)
    print(f"  {collection.count():,} passages indexed")

    print("Loading language model ...")
    model, tokenizer = load_model(adapter_path=adapter)

    demo = build_ui(model, tokenizer, collection, embed_model)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
