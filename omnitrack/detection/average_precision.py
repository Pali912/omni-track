"""Average precision calculation using 101-point interpolation."""

from collections.abc import Sequence


def average_precision_101(
    true_positives: Sequence[bool],
    false_positives: Sequence[bool],
    num_ground_truths: int,
) -> float:
    """Calculate 101-point interpolated average precision.

    Inputs must be ordered by descending prediction confidence.

    Returns:
        Average precision between 0 and 1.
    """

    if num_ground_truths < 0:
        raise ValueError("Ground-truth count cannot be negative.")

    if len(true_positives) != len(false_positives):
        raise ValueError("TP and FP arrays must have equal lengths.")

    if num_ground_truths == 0:
        return 0.0

    tp_count = 0
    fp_count = 0

    recalls = []
    precisions = []

    for tp, fp in zip(
        true_positives,
        false_positives,
        strict=True,
    ):
        if tp == fp:
            raise ValueError(
                "Every evaluated prediction must be either TP or FP."
            )

        tp_count += int(tp)
        fp_count += int(fp)

        recall = tp_count / num_ground_truths
        precision = tp_count / (tp_count + fp_count)

        recalls.append(recall)
        precisions.append(precision)

    interpolated_precisions = []

    for point in range(101):
        recall_level = point / 100.0

        available_precisions = [
            precision
            for recall, precision in zip(
                recalls,
                precisions,
                strict=True,
            )
            if recall >= recall_level
        ]

        interpolated_precisions.append(
            max(available_precisions, default=0.0)
        )

    return sum(interpolated_precisions) / 101.0