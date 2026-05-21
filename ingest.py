"""
Ask a question against the indexed documents.

Usage:
    python scripts/query.py "What is our parental leave policy?"
    python scripts/query.py "Summarise the Q3 board resolutions" --dept legal
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.embedding.indexer import load_store
from src.generation.generator import generate
from src.guardrails.checker import apply_all
from src.retrieval.retriever import retrieve

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Query the RAG assistant")
    parser.add_argument("query", nargs="?", help="Your question")
    parser.add_argument("--dept", help="Filter by department (optional)")
    args = parser.parse_args()

    query = args.query or input("Ask a question: ").strip()
    if not query:
        console.print("[red]No query provided.[/red]")
        sys.exit(1)

    console.print(f"\n[bold cyan]Query:[/bold cyan] {query}\n")

    with console.status("Retrieving relevant documents..."):
        store = load_store()
        docs = retrieve(query, store)

    if not docs:
        console.print("[yellow]No relevant documents found.[/yellow]")
        sys.exit(0)

    with console.status(f"Generating answer from {len(docs)} chunks..."):
        result = generate(query, docs)
        answer, report = apply_all(result.answer, docs)

    # Print answer
    console.print(Panel(Markdown(answer), title="Answer", border_style="green"))

    # Print sources
    table = Table(title="Sources", show_header=True, header_style="bold")
    table.add_column("Source", style="cyan")
    table.add_column("Page")
    table.add_column("Dept")
    for src in result.sources:
        table.add_row(
            src.get("source", "—"),
            str(src.get("page", "—")),
            src.get("dept", "—"),
        )
    console.print(table)

    score = report.get("faithfulness_score", 1.0)
    colour = "green" if score >= 0.75 else "yellow" if score >= 0.5 else "red"
    console.print(f"[{colour}]Faithfulness score: {score:.0%}[/{colour}]")


if __name__ == "__main__":
    main()
