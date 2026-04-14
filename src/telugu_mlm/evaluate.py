from __future__ import annotations

import math
from typing import Any


def summarize_eval_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    eval_loss = metrics.get("eval_loss")
    perplexity = math.exp(eval_loss) if eval_loss is not None and eval_loss < 20 else None
    summary = dict(metrics)
    summary["perplexity"] = perplexity
    return summary
