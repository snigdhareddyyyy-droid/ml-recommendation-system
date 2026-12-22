import pandas as pd


def group_interactions(
    frame: pd.DataFrame
) -> dict[int, set[int]]:

    return {
        int(user): set(map(int, items))
        for user, items in frame.groupby(
            "userId_idx"
        ).movieId_idx
    }


def build_eval_sets(
    history: pd.DataFrame,
    target: pd.DataFrame,
):
    seen = group_interactions(history)

    truth = group_interactions(target)

    # Remove previously observed positives
    truth = {
        user: items - seen.get(user, set())
        for user, items in truth.items()
    }

    # Keep users with at least one eligible target
    truth = {
        user: items
        for user, items in truth.items()
        if items
    }

    return seen, truth