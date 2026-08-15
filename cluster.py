"""Generate DashScope text embeddings for a numbered set of text files."""

import os
from pathlib import Path

from openai import OpenAI


START_INDEX = 1
END_INDEX = 1  # Highest file number to process, for example, 5 for 1.txt to 5.txt.
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def create_client() -> OpenAI:
    """Create a DashScope-compatible client without storing credentials in code."""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY is not set. Add it to your environment before running."
        )

    return OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)


def embed_files(
    end_index: int,
    start_index: int = START_INDEX,
    in_prefix: str = "",
    out_prefix: str = "json",
    in_ext: str = ".txt",
    out_ext: str = ".json",
    model: str = "text-embedding-v4",
    dims: int = 3072,
    overwrite: bool = False,
) -> list[str]:
    """Embed numbered text files and save the complete JSON responses."""
    if start_index < 1 or end_index < start_index:
        raise ValueError("The file index range is invalid.")
    if dims <= 0:
        raise ValueError("dims must be a positive integer.")

    client = create_client()
    saved: list[str] = []

    for index in range(start_index, end_index + 1):
        in_path = Path(f"{in_prefix}{index}{in_ext}")
        out_path = Path(f"{out_prefix}{index}{out_ext}")

        try:
            if out_path.exists() and not overwrite:
                print(f"Skipped existing output: {out_path}")
                continue

            content = in_path.read_text(encoding="utf-8")
            if not content.strip():
                print(f"Skipped empty input: {in_path}")
                continue

            # The complete input text is sent to DashScope. Only use authorized data.
            response = client.embeddings.create(
                model=model,
                input=content,
                dimensions=dims,
                encoding_format="float",
            )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_mode = "w" if overwrite else "x"
            with out_path.open(write_mode, encoding="utf-8") as output_file:
                output_file.write(response.model_dump_json(indent=2))

            print(f"Saved {in_path} -> {out_path}")
            saved.append(str(out_path))

        except FileNotFoundError:
            print(f"Input file not found: {in_path}")
        except FileExistsError:
            print(f"Output appeared during processing and was not overwritten: {out_path}")
        except UnicodeDecodeError:
            print(f"Input is not valid UTF-8: {in_path}")
        except Exception as error:
            # Avoid printing provider responses that could contain sensitive details.
            print(f"Failed to process {in_path} ({type(error).__name__}).")

    return saved


if __name__ == "__main__":
    try:
        embed_files(END_INDEX)
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
