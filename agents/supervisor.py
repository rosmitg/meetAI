import time
from datetime import date
from pydantic import BaseModel

from chains.preprocessor import preprocess_transcript
from chains.extractor import extract_meeting_info
from chains.analyst import analyze_meeting
from chains.writer import write_brief
from agents.memory import retrieve_related_context
from database.meetings import save_meeting, get_sentiment_history


class PipelineResult(BaseModel):
    meeting_id: str
    brief: str
    decisions_count: int
    action_items_count: int
    contradictions_count: int
    risk_flags_count: int
    total_cost_estimate: float
    total_latency_seconds: float
    stage_latencies: dict[str, float]
    stage_costs: dict[str, float]
    steps_completed: list[str]
    errors: list[str]


COST_PER_1K_TOKENS_IN = 0.001
COST_PER_1K_TOKENS_OUT = 0.005

MAX_STEPS = 8
MAX_COST = 0.10


class Supervisor:
    def __init__(self):
        self.steps_completed = []
        self.errors = []
        self.total_cost = 0.0
        self.step_count = 0
        self.stage_latencies = {}
        self.stage_costs = {}

    def _track_cost(self, stage: str, input_tokens: int, output_tokens: int):
        cost = (input_tokens / 1000 * COST_PER_1K_TOKENS_IN) + \
               (output_tokens / 1000 * COST_PER_1K_TOKENS_OUT)
        self.total_cost += cost
        self.stage_costs[stage] = round(cost, 5)

    def _check_budget(self):
        self.step_count += 1
        if self.step_count > MAX_STEPS:
            raise RuntimeError(f"Step budget exceeded ({MAX_STEPS} steps)")
        if self.total_cost > MAX_COST:
            raise RuntimeError(f"Cost budget exceeded (${MAX_COST})")

    async def process_meeting(
        self, raw_transcript: str, title: str, meeting_date: date
    ) -> PipelineResult:
        start_time = time.time()

        stage_start = time.time()
        try:
            self._check_budget()
            pre = await preprocess_transcript(raw_transcript)
            self.steps_completed.append("preprocess")
            if not pre.content_check_passed:
                self.errors.append(
                    f"preprocess: content check failed, missing {pre.missing_entities}"
                )
        except Exception as e:
            self.errors.append(f"preprocess failed: {e}")
            raise
        self.stage_latencies["preprocess"] = round(time.time() - stage_start, 2)

        stage_start = time.time()
        try:
            self._check_budget()
            extraction = await extract_meeting_info(pre.cleaned_transcript)
            self._track_cost("extract", extraction.input_tokens, extraction.output_tokens)
            self.steps_completed.append("extract")
        except Exception as e:
            self.errors.append(f"extract failed: {e}")
            raise
        self.stage_latencies["extract"] = round(time.time() - stage_start, 2)

        stage_start = time.time()
        try:
            self._check_budget()
            brief_text = "\n".join(d.content for d in extraction.decisions)
            meeting_id = await save_meeting(
                title=title, date=meeting_date,
                transcript=raw_transcript, brief=brief_text,
                extraction_result=extraction
            )
            self.steps_completed.append("save_memory")
        except Exception as e:
            self.errors.append(f"save_memory failed: {e}")
            raise
        self.stage_latencies["save_memory"] = round(time.time() - stage_start, 2)

        stage_start = time.time()
        try:
            self._check_budget()
            decisions_text = [d.content for d in extraction.decisions]
            past_context = await retrieve_related_context(
                decisions_text, exclude_meeting_id=meeting_id
            )
            past_sentiment = await get_sentiment_history(exclude_meeting_id=meeting_id)
            self.steps_completed.append("memory_retrieval")
        except Exception as e:
            self.errors.append(f"memory_retrieval failed: {e}")
            past_context, past_sentiment = {}, []
        self.stage_latencies["memory_retrieval"] = round(time.time() - stage_start, 2)

        stage_start = time.time()
        try:
            self._check_budget()
            analysis = await analyze_meeting(
                decisions_text, past_context,
                current_sentiment=extraction.sentiment_signals,
                past_sentiment=past_sentiment
            )
            self._track_cost("analyze", analysis.input_tokens, analysis.output_tokens)
            self.steps_completed.append("analyze")
        except Exception as e:
            self.errors.append(f"analyze failed: {e}")
            class EmptyAnalysis:
                contradictions = []
                recurring_themes = []
                risk_flags = []
            analysis = EmptyAnalysis()
        self.stage_latencies["analyze"] = round(time.time() - stage_start, 2)

        stage_start = time.time()
        try:
            self._check_budget()
            result = await write_brief(
                title=title, date=str(meeting_date),
                decisions=extraction.decisions,
                action_items=extraction.action_items,
                open_questions=extraction.open_questions,
                contradictions=analysis.contradictions,
                recurring_themes=analysis.recurring_themes,
                risk_flags=analysis.risk_flags
            )
            self._track_cost("write", result["input_tokens"], result["output_tokens"])
            self.steps_completed.append("write")
        except Exception as e:
            self.errors.append(f"write failed: {e}")
            raise
        self.stage_latencies["write"] = round(time.time() - stage_start, 2)

        total_latency = time.time() - start_time

        return PipelineResult(
            meeting_id=str(meeting_id),
            brief=result["brief"],
            decisions_count=len(extraction.decisions),
            action_items_count=len(extraction.action_items),
            contradictions_count=len(analysis.contradictions),
            risk_flags_count=len(analysis.risk_flags),
            total_cost_estimate=round(self.total_cost, 5),
            total_latency_seconds=round(total_latency, 2),
            stage_latencies=self.stage_latencies,
            stage_costs=self.stage_costs,
            steps_completed=self.steps_completed,
            errors=self.errors,
        )