import math


def compare_loss_lists(ref_losses, test_losses, tol=1e-3):
    """
    Compare two loss traces.

    We validate correctness *before* running scaling experiments.
    A fixed random seed guarantees identical weight initialisation and
    identical data ordering across runs so that divergence is purely due
    to implementation bugs, not statistical noise.

    We check relative closeness rather than bitwise equality because
    DDP averages gradients across ranks (mathematically equivalent to a
    larger batch) which can introduce small floating-point differences
    due to reduction ordering.
    """
    if len(ref_losses) != len(test_losses):
        return False, (
            f"Different lengths: {len(ref_losses)} vs {len(test_losses)}"
        )
    for i, (a, b) in enumerate(zip(ref_losses, test_losses)):
        if abs(a - b) > tol:
            return False, (
                f"Mismatch at step {i}: ref={a:.6f}  test={b:.6f}  "
                f"delta={abs(a-b):.6e}  tol={tol}"
            )
    return True, "Loss curves match within tolerance"


def perplexity_from_loss(loss):
    return math.exp(loss)
