DISCLAIMER = "AI-generated draft for educational demo only, not for medical diagnosis"

def _get_name(item):
    return item.get("name") or item.get("label") or item.get("class") or item.get("finding") or "Unknown"

def _get_score(item):
    s = item.get("score")
    if s is None:
        s = item.get("probability")
    if s is None:
        s = item.get("confidence")
    if s is None:
        s = 0
    try:
        return float(s)
    except:
        return 0

def build_draft_report(predictions, model_loaded):
    """Build a non-diagnostic report using only model score outputs."""
    if not model_loaded or not predictions:
        return {
            "findings": ["No model-based findings are available for this upload."],
            "impression": "Analysis was not completed; no conclusion can be drawn.",
            "disclaimer": DISCLAIMER,
        }

    filtered = [p for p in predictions if _get_name(p) != 'No Finding']
    top = filtered[0] if filtered else predictions[0]
    top_name = _get_name(top)
    top_score = _get_score(top)
    findings = [
        f"Highest model score: {top_name} ({top_score * 100:.1f}%).",
        "The score is a model output and is not a confirmed radiographic finding.",
    ]
    if len(predictions) > 1:
        secondary = ", ".join(
            f"{_get_name(item)} ({_get_score(item) * 100:.1f}%)"
            for item in filtered[1:]
        )
        findings.append(f"Other top model scores: {secondary}.")

    if top_score < 0.25:
        impression = (
            "No finding score exceeded 25%. This model output does not rule out an abnormality; "
            "review the image independently."
        )
    else:
        impression = (
            f"Highest model score: {top_name} ({top_score * 100:.1f}%). "
            "Requires independent review of the original image."
        )
    return {
        "findings": findings,
        "impression": impression,
        "disclaimer": DISCLAIMER,
    }
