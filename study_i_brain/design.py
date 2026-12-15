"""Temporal partitions and participant-isolated encoding designs."""

from dataclasses import dataclass

import numpy as np

from study_i_temporal.grid import BLOCK_TRS, N_TRS

from .inputs import Inputs

BLOCKS = np.arange(N_TRS) // BLOCK_TRS


@dataclass(frozen=True)
class Design:
    """One outer fold with per-target labels isolated from the fitting interface."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    groups: np.ndarray
    train_trs: np.ndarray
    test_trs: np.ndarray
    train_languages: tuple[str, ...]
    train_participant_slots: tuple[int, ...]
    targets: tuple[tuple[int, int, int], ...]  # (shift, training target column, evaluated participant slot)
    test_target_raw: np.ndarray
    test_original_raw: np.ndarray
    test_response_trs: np.ndarray


def outer_split(fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Split the original grid into one held-out block and nine training blocks."""
    if not 0 <= fold < N_TRS // BLOCK_TRS:
        raise ValueError(f"Unknown outer fold {fold}")
    return np.flatnonzero(BLOCKS != fold), np.flatnonzero(BLOCKS == fold)


def inner_splits(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five chronological validation groups over nine outer-training blocks."""
    ordered = np.unique(groups)
    if len(ordered) != 9:
        raise ValueError("Strict inner CV expects nine distinct outer-training blocks")
    splits = []
    for block_ids in np.array_split(ordered, 5):
        test = np.isin(groups, block_ids)
        splits.append((np.flatnonzero(~test), np.flatnonzero(test)))
    return splits


def response_indices(indices: np.ndarray, shift: int, subset_shift: bool) -> np.ndarray:
    """Select the unshifted response index evaluated at each grid position."""
    return np.roll(indices, shift) if subset_shift else (indices - shift) % N_TRS


def design(inputs: Inputs, condition: str, language: str, languages: tuple[str, ...],
           layer: int, fold: int, shifts: tuple[int, ...], strict: bool,
           across_null: str = "author") -> Design:
    """Keep author ordering and isolate target language/participant and temporal block."""
    train_trs, test_trs = outer_split(fold)
    vectors = inputs.missing if strict else inputs.original
    response = inputs.responses[language].values
    x_test = vectors[language][layer][test_trs]
    y_train, raw, original, response_trs, targets = [], [], [], [], []
    if condition == "WITHIN":
        x_train = vectors[language][layer][train_trs]
        groups = BLOCKS[train_trs]
        train_languages = (language,)
        slots = (0, 1)
        for shift in shifts:
            train_indices = response_indices(train_trs, shift, False)
            test_indices = response_indices(test_trs, shift, False)
            for slot in slots:
                targets.append((shift, len(y_train), 1 - slot))
                y_train.append(response[slot, train_indices])
                raw.append(response[1 - slot, test_indices])
                original.append(response[1 - slot, test_trs])
                response_trs.append(test_indices)
    elif condition == "ACROSS":
        if across_null not in {"author", "demo"}:
            raise ValueError("Unknown ACROSS circular-shift procedure")
        train_languages = tuple(lang for lang in languages if lang != language)
        unique = np.concatenate([vectors[lang][layer][train_trs] for lang in train_languages])
        x_train = np.concatenate([unique, unique])
        groups = np.tile(BLOCKS[train_trs], 2 * len(train_languages))
        slots = (0, 1)
        for shift in shifts:
            train_indices = response_indices(train_trs, shift, across_null == "author")
            test_indices = response_indices(test_trs, shift, across_null == "author")
            for slot in slots:
                targets.append((shift, len(y_train), slot))
                raw.append(response[slot, test_indices])
                original.append(response[slot, test_trs])
                response_trs.append(test_indices)
            y_train.append(np.concatenate([inputs.responses[lang].values[slot, train_indices]
                                           for slot in slots for lang in train_languages]))
    else:
        raise ValueError(f"Unknown condition {condition}")
    return Design(x_train, x_test, np.column_stack(y_train), groups, train_trs, test_trs, train_languages, slots,
                  tuple(targets), np.column_stack(raw), np.column_stack(original), np.column_stack(response_trs))
