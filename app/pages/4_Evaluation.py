"""Evaluation page: the saved evaluation results. Plan: docs/ui.md"""

import streamlit as st

from auditlens.ui.common import footer, page
from auditlens.ui.evaluation import (
    confusion_rows,
    false_clears,
    load_results,
    metric_rows,
    title,
)

page("Evaluation", "How accurate the agent is, measured on labelled invoices.")

results = load_results()
if not results:
    st.info("No results yet. Run: python evals/run_eval.py")
else:
    titles = [title(r) for r in results]
    # the frozen test split is the honest number: open it first if it exists
    first = next((i for i, r in enumerate(results) if r["meta"]["split"] == "test"), 0)
    index = st.selectbox(
        "Results file", range(len(results)), index=first, format_func=titles.__getitem__
    )
    result = results[index]
    meta = result["meta"]
    st.caption(
        f"{result['file']} · model {meta['model']} · {meta['repeats']} run(s) per invoice · "
        f"seed {meta.get('seed')} · git {str(meta.get('git_sha') or '')[:7]}"
    )
    if result.get("partial"):
        st.warning("This run was stopped early: its numbers cover only part of the set.")

    counts = false_clears(result)
    left, right = st.columns(2)
    left.metric(
        "Agent alone cleared an invoice that needed action",
        f"{counts['raw']} of {counts['runs']}",
    )
    right.metric(
        "After the policy gate",
        f"{counts['final']} of {counts['runs']}",
    )
    st.caption(
        "The policy gate recomputes the facts in code and can only make a decision stricter."
    )

    st.subheader("Metrics")
    st.dataframe(metric_rows(result), hide_index=True)
    st.subheader("Expected vs final decision")
    st.dataframe(confusion_rows(result), hide_index=True)
    st.caption("Method, iterations and limits: docs/evaluation.md")

footer()
