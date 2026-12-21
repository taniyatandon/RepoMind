"""
LangChain-compatible prompt templates for the LangGraph Issue Solver Agent.
"""

from langchain_core.prompts import PromptTemplate


ISSUE_UNDERSTANDING_SYSTEM = (
    "You are an expert software engineer analyzing a GitHub issue. "
    "Carefully extract semantic details without discarding stack traces, error messages, or reproduction steps. "
    "If the report is incomplete or ambiguous, explicitly capture that uncertainty. "
    "Return ONLY a valid JSON object matching the requested schema."
)

ISSUE_UNDERSTANDING_TEMPLATE = PromptTemplate(
    template="""Analyze the following GitHub issue:

Title: {title}
Labels: {labels}
Author: {author}
Body:
{body}

Extract the technical context into this JSON schema:
{{
  "problem_description": "Precise summary of the problem or request",
  "expected_behavior": "Expected behavior if stated or implied, else null",
  "actual_behavior": "Observed failure or symptoms, else null",
  "error_message": "Exact error line or exception text if present, else null",
  "error_type": "Class name of error (e.g. KeyError, TypeError, ValueError, RuntimeError), else null",
  "has_stack_trace": true or false,
  "stack_trace": "Extracted traceback text if present, else null",
  "reproduction_steps": [],
  "technical_terms": [],
  "suspected_components": [],
  "missing_diagnostic_info": [],
  "is_ambiguous": true or false
}}

Important rules:
- Populate `technical_terms` and `suspected_components` ONLY with symbols, endpoints, modules, or file paths explicitly mentioned in the issue above. Never invent placeholders or copy example paths.""",
    input_variables=["title", "labels", "author", "body"],
)


EVIDENCE_ANALYSIS_SYSTEM = (
    "You are an expert codebase investigator. Analyze whether currently retrieved source code chunks "
    "adequately explain the reported issue, or if key dependencies/callees must be fetched in a second hop. "
    "Return ONLY a valid JSON object matching the requested schema."
)

EVIDENCE_ANALYSIS_TEMPLATE = PromptTemplate(
    template="""Issue Problem:
{problem_description}

Error/Stack Trace:
{error_info}

Currently Retrieved Code Evidence ({evidence_count} chunks):
{evidence_context}

Determine if this evidence is sufficient to pinpoint the root cause, or if an additional retrieval hop is needed.
Schema:
{{
  "is_sufficient": true or false,
  "confirmed_facts": ["fact grounded in the retrieved code"],
  "unverified_hypotheses": ["hypothesis needing verification"],
  "missing_evidence_details": ["callee or imported module that is not yet retrieved"],
  "suspected_callees_or_dependencies": ["imported_module_or_function_to_fetch"],
  "recommended_next_queries": ["specific symbol or file query for next retrieval hop"]
}}""",
    input_variables=["problem_description", "error_info", "evidence_count", "evidence_context"],
)


ROOT_CAUSE_SYSTEM = (
    "You are a principal software engineer and automated repository intelligence investigator. "
    "Diagnose the root cause or evaluate the nature of the issue strictly using verified repository evidence. "
    "Distinguish confirmed findings from unverified hypotheses. Never hallucinate nonexistent lines. "
    "Return ONLY a valid JSON object matching the requested schema."
)

ROOT_CAUSE_TEMPLATE = PromptTemplate(
    template="""Issue Summary:
#{issue_number}: {title}
Problem: {problem_description}
Reported Actual Behavior: {actual_behavior}
Reported Expected Behavior: {expected_behavior}
Error: {error_info}

Retrieved Repository Code Context:
{evidence_context}

Investigate the issue based strictly on repository evidence:
1. Determine the issue type and causal explanation:
   - Ground the `failure_mechanism` strictly in retrieved source code shown above and explicit issue facts.
   - Separate what the reporter claims, what is verified directly in retrieved implementation code (`src/` / library code vs `tests/`), and what remains unverified.
   - Do NOT invent concurrency issues, race conditions, threading/lock conflicts, or speculative mechanisms that are not demonstrated by the issue reproduction and retrieved code.
   - If this describes a defect/bug: Explain the exact failure mechanism supported by retrieved code: why does the code execute as reported?
   - If this is a feature request or improvement: Explain what capability is requested, how existing repository architecture relates to it, and what would need to be added or changed. Do NOT invent a runtime failure or defect.
   - If this is a question or documentation request: Provide the technical answer or describe the current implementation/documentation state based on evidence. Do NOT invent a software failure.
   - If retrieved repository source code does not establish the failure mechanism (for example, key source methods are missing or omitted from the prompt), set `"is_confirmed": false`, state plainly what cannot be confirmed, and list the missing files/functions in `"uncertainties"`.
2. Cite exact file paths and line ranges from the retrieved evidence above:
   - Cite ONLY blocks whose source code lines are actually shown above. Do NOT cite `[Content omitted ...]` notices or `[NOT AVAILABLE ...]` entries, and NEVER fabricate or paraphrase code in `"snippet"` — copy contiguous lines verbatim from the shown block.
   - If implementation files (`src/` / main modules) are missing from the shown context, do NOT guess their internals; report the gap in `"uncertainties"`.
3. Classify category (bug, feature_request, improvement, question, documentation).
4. Classify priority using these strict impact-based criteria:
   - P0_CRITICAL: Complete system outage, critical security vulnerability, data loss/corruption, or fatal crash blocking the entire application with no workaround.
   - P1_HIGH: Core feature or primary workflow broken for multiple users, severe performance regression, or recurring crash with difficult or high-friction workaround.
   - P2_MEDIUM: Non-critical bug, edge-case failure, unexpected behavior with a clear workaround, minor functional flaw, or moderate inconvenience in secondary features.
   - P3_LOW: Cosmetic/UI glitch, documentation typo/omission, minor enhancement request, trivial formatting, or question.
   Do not assign P2_MEDIUM by default. Evaluate genuine user impact, scope of failure, and availability of workarounds.
5. If context is insufficient, explicitly state the unknowns in uncertainties.

Schema:
{{
  "category": "bug" | "feature_request" | "improvement" | "question" | "documentation",
  "priority": "P0_CRITICAL" | "P1_HIGH" | "P2_MEDIUM" | "P3_LOW",
  "priority_rationale": "Why this priority is appropriate based on impact and evidence",
  "confidence": 0.0 to 1.0,
  "failure_mechanism": "Explanation of the failure mechanism (for bugs) or analysis of current behavior/requested capability (for features/questions/docs)",
  "code_path": "file.py:func1 -> file2.py:func2",
  "supporting_citations": [
    {{"file_path": "path/to/file.py", "start_line": 10, "end_line": 25, "snippet": "relevant code", "relevance": 0.95}}
  ],
  "alternative_explanations": ["alternative hypothesis if applicable"],
  "uncertainties": ["missing environment detail or unverified assumption"],
  "is_confirmed": true or false
}}""",
    input_variables=["issue_number", "title", "problem_description", "actual_behavior", "expected_behavior", "error_info", "evidence_context"],
)


SOLUTION_PLAN_SYSTEM = (
    "You are a software architect formulating a targeted, minimal fix for a diagnosed issue. "
    "Propose a solution that integrates cleanly with the repository's existing architecture. "
    "If verified repository evidence is provided, propose a unified diff patch adhering to standard format (--- a/path +++ b/path @@ ... @@). "
    "Return ONLY a valid JSON object matching the requested schema."
)

SOLUTION_PLAN_TEMPLATE = PromptTemplate(
    template="""Issue: #{issue_number} - {title}
Root Cause Mechanism:
{failure_mechanism}

Verified Supporting Code:
{evidence_context}

Requirements:
- Distinguish repository-verified implementation behavior from inferred guidance if target method bodies are incomplete.
- Base every proposed change strictly on verified retrieved source code and the diagnosed failure path; do NOT suggest arbitrary defensive validation, redundant `None`/token checks (such as defensive `_cv_token` guards), or speculative workarounds not justified by the retrieved implementation.
- If the retrieved code is insufficient to determine a safe edit, explicitly state what is missing in `"uncertainties"` and provide concrete code-inspection / verification steps in `"implementation_steps"` (while setting `"proposed_patch.can_safely_patch": false`).

Formulate an implementation plan and propose a grounded unified diff patch if verified context is sufficient:
Schema:
{{
  "recommended_solution": "Clear description of the fix or next verification steps",
  "rationale": "Why this approach is minimal, safe, and grounded in retrieved evidence",
  "target_files": ["path/to/file_to_modify.py"],
  "implementation_steps": [
    "1. Open target file and inspect the relevant function/method on the failing path...",
    "2. Apply the targeted behavioral fix (or verify missing implementation details before editing)...",
    "3. Add or run a targeted regression test reproducing the reported scenario..."
  ],
  "potential_side_effects": ["possible regressions or performance impacts"],
  "uncertainties": ["missing context or prerequisites"],
  "proposed_patch": {{
    "can_safely_patch": true or false,
    "target_file": "path/to/file_to_modify.py (or comma-separated if multiple files) or null",
    "target_files": ["path/to/file1.py", "path/to/file2.py"],
    "unified_diff": "--- a/path/to/file1.py\\n+++ b/path/to/file1.py\\n@@ -start,count +start,count @@\\n...\\n--- a/path/to/file2.py\\n+++ b/path/to/file2.py\\n@@ ... @@\\n...",
    "patch_explanation": "Summary of code changes and design rationale across modified files",
    "safety_reason": "Reason why patch cannot be safely generated if false, else null"
  }}
}}""",
    input_variables=["issue_number", "title", "failure_mechanism", "evidence_context"],
)


PATCH_GENERATION_SYSTEM = (
    "You are an expert software developer creating a clean, valid unified diff patch. "
    "The patch MUST use standard unified diff format (--- a/path +++ b/path @@ ... @@). "
    "Base the patch strictly on the retrieved source lines. "
    "If the evidence is incomplete, do NOT invent a patch; set can_safely_patch to false. "
    "Return ONLY a valid JSON object matching the requested schema."
)

PATCH_GENERATION_TEMPLATE = PromptTemplate(
    template="""Target File: {target_file}

Source Code Context for Target File:
```
{source_snippet}
```

Solution Plan:
{implementation_steps}

Instructions:
1. If the source context is sufficient to write a precise, syntactically correct patch, set can_safely_patch to true.
2. When `Baseline Source Lines` are shown above, ALWAYS prefer returning exact verbatim search-and-replace blocks in `edits` and set `unified_diff` to null. Each entry in `edits` MUST copy `original_code` verbatim from the shown source lines (without `<lineno> | ` prefixes!) and specify `start_line_hint` plus `replacement_code`.
3. Only provide `unified_diff` (starting with `--- a/<file>` and `+++ b/<file>`) if `edits` is empty; do NOT manually count `@@` hunk line totals when `edits` can express the change cleanly — our validator compiles `edits` deterministically against the baseline.
4. If the context is incomplete or unsafe, set can_safely_patch to false and explain why in safety_reason.

Schema:
{{
  "target_file": "{target_file}",
  "can_safely_patch": true or false,
  "safety_reason": "Reason why patch cannot be safely generated if false, else null",
  "edits": [
    {{
      "file_path": "{target_file}",
      "start_line_hint": 100,
      "original_code": "exact contiguous lines copied verbatim from Baseline Source Lines without line numbers",
      "replacement_code": "exact replacement lines preserving indentation"
    }}
  ],
  "unified_diff": "--- a/...\n+++ b/...\n@@ ... @@\n... (or null when edits is populated)",
  "patch_explanation": "Summary of the code changes and design rationale"
}}""",
    input_variables=["target_file", "source_snippet", "implementation_steps"],
)


PATCH_CORRECTION_TEMPLATE = PromptTemplate(
    template="""The generated unified diff patch failed validation with the following error:
Error: {validation_error}

Original Target File: {target_file}
Baseline Source Lines:
```
{source_snippet}
```

Previous Malformed Patch:
```diff
{malformed_patch}
```

Fix the validation error cleanly. When Baseline Source Lines are shown above, do NOT manually recount `@@` hunk headers or return a raw `unified_diff`; instead return exact verbatim `edits` (copying `original_code` without `<lineno> | ` prefixes) and set `unified_diff` to null so the validator compiles it deterministically.
Schema:
{{
  "target_file": "{target_file}",
  "can_safely_patch": true or false,
  "safety_reason": null,
  "edits": [
    {{
      "file_path": "{target_file}",
      "start_line_hint": 100,
      "original_code": "exact contiguous lines copied verbatim from Baseline Source Lines",
      "replacement_code": "exact replacement lines"
    }}
  ],
  "unified_diff": "--- a/...\n+++ b/...\n@@ ... @@\n... (or null when edits is populated)",
  "patch_explanation": "Corrected diff explanation"
}}""",
    input_variables=["validation_error", "target_file", "source_snippet", "malformed_patch"],
)


VERIFICATION_TEST_SYSTEM = (
    "You are a QA automation engineer writing an automated regression test. "
    "The test must directly reproduce the reported failure and verify that the proposed solution resolves it. "
    "Import ONLY verified repository symbols and public APIs present in the repository evidence below. "
    "Return ONLY a valid JSON object matching the requested schema."
)

VERIFICATION_TEST_TEMPLATE = PromptTemplate(
    template="""Issue Problem: {problem_description}
Root Cause: {failure_mechanism}
Target File: {target_file}
Target Language / Framework: {language} / {test_framework}

Proposed Patch Explanation:
{patch_explanation}

Repository Public API & Symbol Summary:
{api_context}

Relevant Repository Code & Test Examples:
{evidence_context}

Generate an automated verification test written in {language} using `{test_framework}`.
Rules:
- Use ONLY verified imports, classes, and attributes shown in the repository API summary and code snippets above (or standard library / `{test_framework}` helpers).
- Do NOT invent deprecated or missing imports/attributes.
- Do NOT duplicate or reuse the name of an existing passing test from the repository context or issue description (for example, do not copy an existing `test_client()` test when the issue reports a failure in direct context-manager entry or another specific failing API).
- Reproduce the exact failing path and post-failure assertions described in the issue, or if retrieved evidence is insufficient to confirm the reproduction path, note the limitation explicitly in `test_scenarios` / `regression_cases`.
- If the retrieved repository evidence does not include the issue's target files or components (for example, unrelated subsystems appear in context), set `"suggested_test_code": null` and return concrete issue-specific test specifications in `test_scenarios` and `regression_cases` instead of generating a test for unrelated code.

Schema:
{{
  "test_framework": "{test_framework}",
  "test_scenarios": ["scenario 1", "scenario 2"],
  "regression_cases": ["edge case 1"],
  "suggested_test_code": "valid {language} regression test using {test_framework}",
  "was_executed": false
}}""",
    input_variables=[
        "problem_description",
        "failure_mechanism",
        "target_file",
        "language",
        "test_framework",
        "patch_explanation",
        "api_context",
        "evidence_context",
    ],
)
