import argparse

from dotenv import load_dotenv

from app.analysis import analyze
from app.config import get_settings
from app.data_io import load_transcripts
from app.db import has_all_signals_saved, init_db, save_analysis
from app.llm import get_openai_client


def run(dataset, prompt_version, conn, client, model, prompts_dir, base_dir="."):
    transcripts = load_transcripts(dataset, base_dir=base_dir)
    analyzed = skipped = 0
    failed = []
    for call_id, record in transcripts.items():
        if has_all_signals_saved(conn, call_id, prompt_version):
            skipped += 1
            continue
        try:
            result = analyze(record["turns"], prompt_version, client, model, prompts_dir=prompts_dir)
            save_analysis(conn, call_id, prompt_version, result)
        except Exception as exc:
            failed.append({"call_id": call_id, "error": str(exc)})
            continue
        analyzed += 1
    return {"analyzed": analyzed, "skipped": skipped, "failed": failed}


def main(argv: list[str] | None = None) -> None:
    load_dotenv()  # loaded once at CLI startup; get_settings() itself never loads .env

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dev", "test"], required=True)
    parser.add_argument("--prompt-version", required=True)
    args = parser.parse_args(argv)

    settings = get_settings()
    conn = init_db(settings.db_path)
    client = get_openai_client()

    summary = run(
        args.dataset,
        args.prompt_version,
        conn,
        client,
        settings.openai_model,
        settings.prompts_dir,
        base_dir=settings.base_dir,
    )

    print(f"analyzed: {summary['analyzed']}, skipped: {summary['skipped']}")
    for failure in summary["failed"]:
        print(f"{failure['call_id']}: {failure['error']}")


if __name__ == "__main__":
    main()
