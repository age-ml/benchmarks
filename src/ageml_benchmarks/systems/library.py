"""AGE-ML itself, with the variants of its specification."""

import json
from collections.abc import Mapping
from string import Template

from ageml import api
from ageml.domain import digest
from ageml.execution import LocalBackend
from ageml.llm import Broker, Exchange, Journal, LLMFailure, LLMRequest
from ageml.runs import RunReport

from ageml_benchmarks.resources import FILE_PLAN_PROMPT
from ageml_benchmarks.systems.jobs import Job, Outcome, Unreachable, agreement
from ageml_benchmarks.systems.variants import Draft, compose, pin, specialize

REPAIRS = 2
FEW_PLANS = 5  # about as many as a narrow shortlist


def age_ml(job: Job) -> Outcome:
    """AGE-ML with the paper's specification or one of its variants."""
    draft = compose(job.dataset, job.profile, job.seed, job.split_seed, job.system.strategy)
    variant, violation = job.system.variant, None
    if plans := FEW_PLANS if variant == "few-plans" else job.system.plans:
        draft = draft.changed(budget={**draft.document["budget"], "plans": plans})
    if variant == "adaptive":
        draft = draft.changed(search={**draft.document["search"], "turns": "adaptive"})
    if job.system.stop_after is not None:
        first = min(job.system.stop_after, job.profile.folds - 1)
        draft = draft.changed(search={**draft.document["search"], "stop_after": first})
    journal = Journal(10)
    broker = None if job.llm is None else job.broker(job.llm)
    if variant == "poor":
        draft = draft.unconstrained()
    elif variant == "specific":
        draft = specialize(draft, job.development)
    try:
        if variant == "no-csp":
            assert broker is not None
            pinned = pin(draft, _proposed(draft, job, broker, journal))
            violation = _violation(pinned, job)
            draft = pinned.unconstrained()
        if variant == "advised":
            assert job.llm is not None
            search = {**draft.document["search"], "prioritizer": "llm"}
            if job.system.shortlist is not None:
                search["shortlist"] = job.system.shortlist
            draft = draft.changed(llm=job.llm.model_dump(mode="json"), search=search)
        elif job.llm is not None:
            repairs = 0 if variant == "no-repair" else REPAIRS
            draft = draft.changed(
                llm=job.llm.model_dump(mode="json"),
                generation={"source": "llm", "repairs": repairs},
            )
        report = api.run(
            job.data,
            draft.specification(),
            runs_dir=job.folder,
            backend=job.backend if job.llm and variant != "advised" else job.fits or LocalBackend(),
            broker=broker,
            cancel=job.cancel,
        )
    except ValueError as error:
        return _used(Outcome(violation=violation, failure=str(error)), journal.exchanges)
    if job.cancel.is_set():
        raise Unreachable(getattr(job.fits, "stopped", None) or "another cell stopped the campaign")
    return _used(_read(job, report, violation), [*journal.exchanges, *report.exchanges])


def _proposed(draft: Draft, job: Job, broker: Broker, journal: Journal) -> Mapping[str, str | None]:
    """The plan a language model proposes when no solver restricts it."""
    options: dict[str, list[str | None]] = {
        name: [*step["candidates"], *([None] if step.get("optional") else [])]
        for name, step in draft.document["steps"].items()
    }
    template = FILE_PLAN_PROMPT.read_text(encoding="utf-8")
    shown = {key: draft.document[key] for key in ("task", "pipeline", "steps", "constraints")}
    facts = api.plan(job.data, draft.specification()).profile
    request = LLMRequest(
        purpose="judgment",
        subject=draft.specification().fingerprint,
        llm=broker.llm,
        prompt="no-csp@2",
        prompt_digest=digest(template.encode()),
        text=Template(template).substitute(
            specification=json.dumps(shown, indent=1), facts=facts.model_dump_json(indent=1)
        ),
        response_schema=json.dumps(
            {
                "type": "object",
                "properties": {step: {"enum": uses} for step, uses in options.items()},
                "required": list(options),
            }
        ),
    )
    reply = broker.ask(request, journal)
    if isinstance(reply, LLMFailure):
        raise ValueError(f"no plan was proposed: {reply.message}")
    answer = json.loads(reply.text)
    return {
        step: use if isinstance(use := answer.get(step), str) and use else None for step in options
    }


def _violation(pinned: Draft, job: Job) -> str | None:
    """What the general specification has against the only plan it is left with."""
    try:
        report = api.plan(job.data, pinned.specification())
    except ValueError as error:
        return str(error)
    if report.plans:
        return None
    return ", ".join(r for r in report.conflicting_rules if r != "pinned") or report.status


def _read(job: Job, report: RunReport, violation: str | None) -> Outcome:
    failures = [
        {a.failure.kind for t in c.trials for a in t.attempts if a.failure}
        for c in report.configurations
        if c.status == "failed"
    ]
    late = sum("timeout" in kinds for kinds in failures)
    refused = sum(written.accepted is None for written in report.generations)
    best, final = report.best, report.final_evaluation
    result = final.result if final else None
    failure = None
    if best is None:
        messages = [a.failure for c in report.configurations for t in c.trials for a in t.attempts]
        first = next((f"; {f.kind}: {f.message}" for f in messages if f), "")
        failure = f"no pipeline completed ({report.reason}){first}"
    elif result is None:
        reason = (final and final.failure) or (report.final_model and report.final_model.failure)
        failure = f"no final test: {reason.message if reason else report.reason}"
    agreed = None
    if result is not None and job.dataset.task == "clustering":
        rows = sorted(result.predictions, key=lambda item: item.row_id)
        agreed = agreement(job, [item.label for item in rows])
    return Outcome(
        validation=best.score if best else None,
        test=result.score if result else None,
        agreement=agreed,
        evaluated=sum(c.status in ("complete", "stopped") for c in report.configurations),
        failed=len(failures) - late + refused,
        timed_out=late,
        violation=violation,
        failure=failure,
        pipeline=" > ".join(n.candidate_id for n in best.plan.walk()) if best else "",
        run=report.run_id,
    )


def _used(outcome: Outcome, exchanges: list[Exchange]) -> Outcome:
    """Add what the language model was asked, unless it was away for part of the time."""
    answered = {e.request.fingerprint for e in exchanges if e.completion}
    for exchange in exchanges:
        lost = exchange.failure is not None and exchange.failure.kind == "unavailable"
        if lost and exchange.request.fingerprint not in answered:
            assert exchange.failure is not None
            raise Unreachable(f"{exchange.request.llm.model}: {exchange.failure.message}")
    completions = [e.completion for e in exchanges if e.completion]
    return outcome.model_copy(
        update={
            "requests": len(exchanges),
            "input_tokens": sum(c.input_tokens or 0 for c in completions),
            "output_tokens": sum(c.output_tokens or 0 for c in completions),
        }
    )
