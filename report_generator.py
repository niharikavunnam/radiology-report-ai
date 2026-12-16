DISCLAIMER = "AI-generated draft for educational demo only, not for medical diagnosis"


def build_draft_report(predictions, model_loaded):
    """Build a non-diagnostic report using only model score outputs."""
    if not model_loaded or not predictions:
        return {
            "findings": ["No model-based findings are available for this upload."],
            "impression": "Analysis was not completed; no conclusion can be drawn.",
            "disclaimer": DISCLAIMER,
        }

    top = predictions[0]
    findings = [
        f"Highest model score: {top['name']} ({top['score'] * 100:.1f}%).",
        "The score is a model output and is not a confirmed radiographic finding.",
    ]
    if len(predictions) > 1:
        secondary = ", ".join(
            f"{item['name']} ({item['score'] * 100:.1f}%)"
            for item in predictions[1:]
        )
        findings.append(f"Other top model scores: {secondary}.")

    if top["score"] < 0.25:
        impression = "No significant abnormality detected - Normal study"
    else:
        impression = (
            f"Highest model score: {top['name']} ({top['score'] * 100:.1f}%). "
            "Requires independent review of the original image."
        )

    return {"findings": findings, "impression": impression, "disclaimer": DISCLAIMER}
