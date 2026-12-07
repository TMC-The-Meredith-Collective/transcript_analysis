"""The analysis pipeline: from transcript text to a validated AnalysisResult.

Order of work: ingest, identify the language, redact, then every later
stage runs on redacted text only. Each stage ends in exactly one status:

- completed: it ran (an empty output means it found nothing);
- skipped: it could not run here, with a warning saying why (no provider
  installed, language outside its tier, nothing to summarise);
- failed: it raised unexpectedly; the warning names the error type only;
- not_applicable: it does not apply to this input (transcription of text).

Ingest, language ID, redaction and the report are required. If one of them
cannot complete there is no valid result, and the error propagates.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from nlp_ta import analysis, domain, models
from nlp_ta.config import (
    MAX_TEXT_FILE_BYTES,
    MAX_TEXT_FILE_MB,
    SUMMARY_SENTENCES_DEFAULT,
    SUMMARY_SENTENCES_MAX,
    SUMMARY_SENTENCES_MIN,
)
from nlp_ta.errors import InputError, ProviderUnavailable
from nlp_ta.ingest import decode, detect_format, parse_text
from nlp_ta.language_id import identify
from nlp_ta.observability import get_logger
from nlp_ta.redact import SpeakerRedactor, phone_regions, redact, strip_placeholders
from nlp_ta.schema import (
    AnalysisResult,
    AnalysisWarning,
    RedactionReport,
    Segment,
    SourceFormat,
    SpeakerStats,
    StageProvenance,
    Transcript,
)
from nlp_ta.stages import Stage, StageStatus, stages_for
from nlp_ta.text import count_words, split_sentences

_log = get_logger("nlp_ta.pipeline")

# Stages that depend on the language tier; see nlp_ta.stages.
_ANALYSIS_STAGES = (
    Stage.SEGMENT,
    Stage.SENTIMENT,
    Stage.ENTITIES,
    Stage.KEYPHRASES,
    Stage.TOPICS,
    Stage.SUMMARY,
    Stage.DOMAIN,
)


@dataclass
class _StageInfo:
    """Provider details a stage may refine once it knows them."""

    provider: str
    model: str | None = None
    model_revision: str | None = None


class _Run:
    """Statuses, provenance and warnings for one analysis."""

    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.status: dict[Stage, StageStatus] = dict.fromkeys(Stage, StageStatus.NOT_APPLICABLE)
        self.provenance: list[StageProvenance] = []
        self.warnings: list[AnalysisWarning] = []

    def _event(self, level: int, event: str, **fields: object) -> None:
        _log.log(level, event, extra={"trace_id": self.trace_id, **fields})

    @contextmanager
    def stage(self, stage: Stage, provider: str, model: str | None = None) -> Iterator[_StageInfo]:
        """Run a stage; it completes unless the body skips it or raises."""
        info = _StageInfo(provider, model)
        started = time.perf_counter()
        try:
            yield info
        except ProviderUnavailable as unavailable:
            self.skip(stage, unavailable.code, unavailable.message)
            return
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        if self.status[stage] is StageStatus.SKIPPED:
            return
        self.status[stage] = StageStatus.COMPLETED
        self.provenance.append(
            StageProvenance(
                stage=stage,
                provider=info.provider,
                model=info.model,
                model_revision=info.model_revision,
                duration_ms=duration_ms,
            )
        )
        self._event(
            logging.INFO,
            "stage_completed",
            stage=stage.value,
            status="completed",
            duration_ms=duration_ms,
            provider=info.provider,
        )

    def skip(self, stage: Stage, code: str, message: str) -> None:
        self.status[stage] = StageStatus.SKIPPED
        self.warn(stage, code, message)
        self._event(logging.INFO, "stage_skipped", stage=stage.value, status="skipped", code=code)

    def fail(self, stage: Stage, error: Exception) -> None:
        self.status[stage] = StageStatus.FAILED
        name = type(error).__name__
        self.warn(stage, "stage_failed", f"The {stage.value} stage failed ({name}).")
        self._event(
            logging.ERROR, "stage_failed", stage=stage.value, status="failed", error_type=name
        )

    def warn(self, stage: Stage, code: str, message: str) -> None:
        self.warnings.append(AnalysisWarning(code=code, stage=stage, message=message))

    @contextmanager
    def optional(
        self, stage: Stage, provider: str, model: str | None = None
    ) -> Iterator[_StageInfo]:
        """Like stage(), but an unexpected error marks the stage failed instead of raising."""
        try:
            with self.stage(stage, provider, model) as info:
                yield info
        except Exception as error:  # an optional stage must not sink the result
            self.fail(stage, error)


def analyze_text(
    content: str,
    *,
    source_format: SourceFormat | str,
    source_name: str = "transcript",
    language: str | None = None,
    summary_sentences: int = SUMMARY_SENTENCES_DEFAULT,
    trace_id: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> AnalysisResult:
    """Analyse transcript text and return the validated result.

    `language` skips detection when the caller knows it. Raises InputError
    when the input cannot be analysed.
    """
    if not SUMMARY_SENTENCES_MIN <= summary_sentences <= SUMMARY_SENTENCES_MAX:
        raise InputError(
            "invalid_summary_sentences",
            f"summary_sentences must be from {SUMMARY_SENTENCES_MIN} to {SUMMARY_SENTENCES_MAX}.",
        )
    run = _Run(trace_id or uuid.uuid4().hex)
    created_at = (clock or (lambda: datetime.now(UTC)))()
    started = time.perf_counter()
    source_format = SourceFormat(source_format)
    run._event(logging.INFO, "analysis_started", source_format=source_format.value)

    with run.stage(Stage.INGEST, "nlp_ta.ingest"):
        raw, ingest_warnings = parse_text(content, source_format, source_name)
        run.warnings.extend(ingest_warnings)

    with run.stage(Stage.LANGUAGE_ID, "language-id") as info:
        detection, uncertain = identify(raw.full_text(), language)
        info.provider = detection.detector
        if uncertain:
            run.warn(
                Stage.LANGUAGE_ID,
                "language_uncertain",
                f"The language could not be identified with confidence "
                f"({detection.confidence:.2f}); it is reported as undetermined.",
            )
    tag = detection.language

    with run.stage(Stage.REDACT, "pii-recognizers", f"phonenumbers {version('phonenumbers')}"):
        transcript, report = _redact(raw, tag)
        # Names and street addresses need the entity model; say so on every
        # result rather than let redaction.applied imply they were covered.
        run.warn(
            Stage.REDACT,
            "names_not_redacted",
            "Names and street addresses are not redacted: no entity model is installed. "
            "Formatted identifiers (email, phone, card, IBAN, IP) are.",
        )
        if not phone_regions(tag)[1]:
            run.warn(
                Stage.REDACT,
                "phone_regions_unknown",
                f"No national phone number formats are known for {tag!r}; phone numbers are "
                "redacted in international (+) format and US and UK formats only.",
            )

    plan = stages_for(detection.tier, audio=False)
    for stage in _ANALYSIS_STAGES:
        if stage not in plan:
            run.skip(
                stage,
                "language_not_supported",
                f"The {stage.value} stage does not support language {tag!r} "
                f"(tier {detection.tier.name}).",
            )

    text = transcript.full_text()
    segments = [(segment.index, segment.text) for segment in transcript.segments]
    sentiment = summary = None
    keyphrases = domain_mentions = ()

    if Stage.SEGMENT in plan:
        with run.optional(Stage.SEGMENT, "rule-based-splitter"):
            for _, segment_text in segments:
                split_sentences(segment_text, tag)
    if Stage.SENTIMENT in plan:
        with run.optional(Stage.SENTIMENT, "transformers-sentiment") as info:
            sentiment = analysis.sentiment_result(
                [(s.index, s.speaker, s.text) for s in transcript.segments], tag
            )
            spec = models.REGISTRY["sentiment"]
            info.provider, info.model, info.model_revision = (
                spec.provider,
                spec.repo_id,
                spec.revision,
            )
        if run.status[Stage.SENTIMENT] is not StageStatus.COMPLETED:
            sentiment = None
    if Stage.ENTITIES in plan:
        run.skip(
            Stage.ENTITIES,
            "provider_unavailable",
            "No entity model is installed; the entities stage needs the model providers.",
        )
    if Stage.KEYPHRASES in plan:
        with run.optional(Stage.KEYPHRASES, analysis.KEYPHRASE_PROVIDER):
            keyphrases = tuple(analysis.keyphrases(text, tag))
    if Stage.TOPICS in plan:
        run.skip(
            Stage.TOPICS,
            "provider_unavailable",
            "No embedding model is installed; the topics stage needs the model providers.",
        )
    if Stage.SUMMARY in plan:
        with run.optional(Stage.SUMMARY, analysis.SUMMARY_METHOD):
            summary = analysis.summarise(segments, tag, summary_sentences)
            if summary is None:
                run.skip(Stage.SUMMARY, "nothing_to_summarise", "The transcript has no sentences.")
    if Stage.DOMAIN in plan:
        with run.optional(Stage.DOMAIN, domain.PROVIDER):
            domain_mentions = tuple(domain.telecom_mentions(text, tag))

    with run.stage(Stage.REPORT, "nlp_ta.report"):
        speakers = _speaker_stats(transcript, tag)

    result = AnalysisResult(
        trace_id=run.trace_id,
        created_at=created_at,
        transcript=transcript,
        language=detection,
        redaction=report,
        stage_status=run.status,
        sentiment=sentiment,
        keyphrases=keyphrases,
        summary=summary,
        speakers=speakers,
        domain_mentions=domain_mentions,
        provenance=tuple(run.provenance),
        warnings=tuple(run.warnings),
    )
    run._event(
        logging.INFO,
        "analysis_completed",
        duration_ms=round((time.perf_counter() - started) * 1000, 3),
        segments=len(transcript.segments),
        language=tag,
        tier=detection.tier.name,
        redactions=dict(report.counts),
    )
    return result


def analyze_file(path: str | Path, **options: object) -> AnalysisResult:
    """Read, decode and analyse a transcript file.

    The format comes from the file name unless `source_format` is given.
    """
    file = Path(path)
    too_large = InputError(
        "file_too_large", f"Text transcripts are limited to {MAX_TEXT_FILE_MB} MB."
    )
    try:
        if not file.exists():
            raise InputError("file_not_found", "The transcript file does not exist.")
        if not file.is_file():
            raise InputError("not_a_file", "The transcript path is not a regular file.")
        if file.stat().st_size > MAX_TEXT_FILE_BYTES:
            raise too_large
        source_format = SourceFormat(options.pop("source_format", None) or detect_format(file.name))
        if source_format is SourceFormat.AUDIO:
            raise InputError(
                "unsupported_format",
                "Audio transcription arrives with the voice phase; pass a text transcript for now.",
            )
        # Read at most one byte past the limit, so a file that grew after the
        # size check is still refused without being loaded whole.
        with file.open("rb") as stream:
            data = stream.read(MAX_TEXT_FILE_BYTES + 1)
    except OSError as error:
        raise InputError(
            "file_unreadable", f"The transcript file could not be read ({type(error).__name__})."
        ) from None
    if len(data) > MAX_TEXT_FILE_BYTES:
        raise too_large
    content = decode(data)
    return analyze_text(content, source_format=source_format, source_name=file.name, **options)  # type: ignore[arg-type]


def _redact(raw: Transcript, language: str) -> tuple[Transcript, RedactionReport]:
    speakers = SpeakerRedactor(language, reserved=raw.speakers())
    counts: Counter[str] = Counter()
    segments = []
    for segment in raw.segments:
        text, found = redact(segment.text, language)
        counts.update(found)
        speaker = speakers.redact(segment.speaker) if segment.speaker else None
        segments.append(
            Segment(
                index=segment.index,
                speaker=speaker,
                text=text,
                start_seconds=segment.start_seconds,
                end_seconds=segment.end_seconds,
                language=segment.language,
            )
        )
    counts.update(speakers.counts)
    transcript = Transcript(
        source_name=raw.source_name, source_format=raw.source_format, segments=tuple(segments)
    )
    return transcript, RedactionReport(applied=True, counts=dict(counts))


def _speaker_stats(transcript: Transcript, language: str) -> tuple[SpeakerStats, ...]:
    """Per-speaker counts in one pass over the segments.

    Words exclude redaction placeholders. Talk time is the length of the union
    of the speaker's timed segments, so overlapping cues are not counted twice;
    it is None unless every one of the speaker's segments is timed.
    """
    grouped: dict[str, list[Segment]] = {}
    for segment in transcript.segments:
        if segment.speaker:
            grouped.setdefault(segment.speaker, []).append(segment)
    return tuple(
        SpeakerStats(
            speaker=speaker,
            segment_count=len(own),
            word_count=sum(count_words(strip_placeholders(s.text), language) for s in own),
            talk_time_seconds=_talk_time(own),
        )
        for speaker, own in grouped.items()
    )


def _talk_time(segments: list[Segment]) -> float | None:
    intervals = []
    for segment in segments:
        if segment.start_seconds is None or segment.end_seconds is None:
            return None
        intervals.append((segment.start_seconds, segment.end_seconds))
    total, covered_until = 0.0, float("-inf")
    for start, end in sorted(intervals):
        if end > covered_until:
            total += end - max(start, covered_until)
            covered_until = end
    return round(total, 3)
