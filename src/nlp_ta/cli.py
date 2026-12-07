"""Command line: `nlp-ta analyze FILE` prints the AnalysisResult as JSON.

Exit codes: 0 success, 1 the input cannot be analysed or the output cannot be
written, 2 usage error, 3 unexpected internal error. Errors, usage errors
included, go to stderr as JSON
({"error": {"code": ..., "message": ...}}); logs go to stderr as JSON lines.
Neither ever contains transcript text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

from nlp_ta import __version__, models, schema
from nlp_ta.config import SUMMARY_SENTENCES_DEFAULT, SUMMARY_SENTENCES_MAX, SUMMARY_SENTENCES_MIN
from nlp_ta.errors import NlpTaError
from nlp_ta.observability import configure_logging, get_logger
from nlp_ta.pipeline import analyze_file
from nlp_ta.schema import SourceFormat

EXIT_OK, EXIT_INPUT, EXIT_USAGE, EXIT_INTERNAL = 0, 1, 2, 3
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _summary_length(value: str) -> int:
    number = int(value)
    if not SUMMARY_SENTENCES_MIN <= number <= SUMMARY_SENTENCES_MAX:
        raise argparse.ArgumentTypeError(
            f"must be from {SUMMARY_SENTENCES_MIN} to {SUMMARY_SENTENCES_MAX}"
        )
    return number


class _UsageError(Exception):
    """A command-line usage error, reported in the JSON error envelope."""


class _Parser(argparse.ArgumentParser):
    # argparse prints plain text and exits on a usage error; raise instead so
    # main() can report it as {"error": {"code": "usage", ...}} like any other.
    # Subcommand parsers inherit this class.
    def error(self, message: str) -> NoReturn:
        raise _UsageError(f"{self.prog}: {message}")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="nlp-ta", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"nlp-ta {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="analyse a transcript file")
    analyze.add_argument("file", type=Path, help="transcript: .txt, .vtt, .srt, .csv or .json")
    analyze.add_argument("--language", help="BCP 47 tag; detected when omitted")
    analyze.add_argument(
        "--source-format",
        choices=[f.value for f in SourceFormat if f is not SourceFormat.AUDIO],
        help="override the format implied by the file name",
    )
    analyze.add_argument(
        "--summary-sentences",
        type=_summary_length,
        default=SUMMARY_SENTENCES_DEFAULT,
        help=f"summary length, {SUMMARY_SENTENCES_MIN} to {SUMMARY_SENTENCES_MAX} "
        f"(default {SUMMARY_SENTENCES_DEFAULT})",
    )
    analyze.add_argument("--output", type=Path, help="write the JSON here instead of stdout")
    analyze.add_argument(
        "--log-level",
        type=str.upper,
        choices=_LOG_LEVELS,
        default="WARNING",
        help="log level (default WARNING)",
    )

    schema_command = commands.add_parser("schema", help="print or write the result JSON Schema")
    schema_command.add_argument("--write", metavar="PATH", help="write the schema to PATH")

    models_command = commands.add_parser("models", help="list or download the pinned models")
    model_actions = models_command.add_subparsers(dest="models_action", required=True)
    model_actions.add_parser("list", help="show each model, its pin and whether it is downloaded")
    fetch = model_actions.add_parser(
        "fetch",
        help="download pinned models (the only command that uses the network); "
        "a gated model reads its token from HF_TOKEN",
    )
    fetch.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help=f"models to fetch (default: all): {', '.join(models.REGISTRY)}",
    )
    return parser


def _write_atomically(path: Path, text: str) -> None:
    handle, temporary = tempfile.mkstemp(
        dir=path.parent or ".", prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _models(args: argparse.Namespace) -> int:
    if args.models_action == "list":
        sys.stdout.write(json.dumps(models.status(), indent=2) + "\n")
        return EXIT_OK
    names = args.names or list(models.REGISTRY)
    unknown = [name for name in names if name not in models.REGISTRY]
    if unknown:
        _error("usage", f"Unknown model {unknown[0]!r}; known: {', '.join(models.REGISTRY)}.")
        return EXIT_USAGE
    fetched = []
    for name in names:
        try:
            path = models.fetch(models.REGISTRY[name])
        except NlpTaError as error:
            _error(error.code, error.message)
            return EXIT_INPUT
        except Exception as error:  # network and hub errors: report the type only
            _error("fetch_failed", f"Downloading {name} failed ({type(error).__name__}).")
            return EXIT_INPUT
        fetched.append({"name": name, "path": str(path)})
    sys.stdout.write(json.dumps(fetched, indent=2) + "\n")
    return EXIT_OK


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.exists() and second.exists() and first.samefile(second)
    except OSError:
        return first.resolve() == second.resolve()


def _error(code: str, message: str) -> None:
    sys.stderr.write(json.dumps({"error": {"code": code, "message": message}}) + "\n")


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except _UsageError as error:
        _error("usage", f"{error} (see nlp-ta --help)")
        return EXIT_USAGE
    except SystemExit as exit_:  # --help and --version
        return EXIT_OK if exit_.code in (0, None) else EXIT_USAGE

    if args.command == "schema":
        try:
            return schema.main(["--write", args.write] if args.write else [])
        except OSError as error:
            _error("output_failed", f"The schema could not be written ({type(error).__name__}).")
            return EXIT_INPUT

    if args.command == "models":
        return _models(args)

    if args.output and _same_file(args.output, args.file):
        _error("output_is_input", "--output names the input transcript; choose another path.")
        return EXIT_USAGE

    configure_logging(args.log_level)
    try:
        result = analyze_file(
            args.file,
            source_format=args.source_format,
            language=args.language,
            summary_sentences=args.summary_sentences,
        )
    except NlpTaError as error:
        _error(error.code, error.message)
        return EXIT_INPUT
    except Exception as error:  # report the type only: messages can quote input
        get_logger("nlp_ta.cli").error("internal_error", exc_info=True)
        _error("internal_error", f"Unexpected {type(error).__name__}; see the logs.")
        return EXIT_INTERNAL

    text = result.model_dump_json(indent=2) + "\n"
    if not args.output:
        sys.stdout.write(text)
        return EXIT_OK
    try:
        _write_atomically(args.output, text)
    except OSError as error:
        _error(
            "output_failed",
            f"The result could not be written to the output path ({type(error).__name__}).",
        )
        return EXIT_INPUT
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
