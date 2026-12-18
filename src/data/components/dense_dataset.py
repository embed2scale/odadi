from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from src.data.components.disfor_dataset import (
    NormalizationValue,
    _parse_normalization_stats,
    _partition_by_sample_id,
    _subtract_years,
    load_sensor_arrays,
)
from src.data.components.frames import _filter_annotation_range
from src.data.components.labels import targets_for_dates
from src.data.components.patch_store import open_patch_group
from src.data.components.rumi_store import current_fetch_generator
from src.data.components.sample import DenseTimeSeriesSample, TimeSeries
from src.data.components.sensors import SensorType


class DenseTimeSeriesDataset(Dataset[DenseTimeSeriesSample]):
    """Site-indexed dense sequences with duration windows and random thinning.

    Training starts are uniform over acquisitions whose complete duration window
    contains at least ``t_end`` images and a possible supervised date. The first
    acquisition is preserved; remaining images are sampled uniformly without
    replacement, retrying until supervision survives. Counts combine sensors.
    Validation/test load complete timelines without random sampling.

    Args:
        training: Whether to sample training windows rather than full timelines.
        window_years: Candidate duration, using 365.25 days per year.
        warmup_years: Elapsed duration before supervision, using 365.25 days per year.
        t_end: Total retained acquisition count in each training sequence.
        epoch_multiplier: Number of visits per eligible site/view in a training epoch.
    """

    def __init__(
        self,
        *,
        data_root: str | Path,
        frames: pl.DataFrame,
        labels: pl.DataFrame,
        sensors: list[SensorType],
        disturbance_label_id_map: Mapping[int, int],
        no_disturbance_class_id: int,
        revegetalisation_label_id_map: Mapping[int, int] | None = None,
        ignored_label_codes: list[int] | None = None,
        filtered_label_codes: list[int] | None = None,
        training: bool = True,
        window_years: float = 2.5,
        warmup_years: float = 1.5,
        t_end: int = 200,
        epoch_multiplier: int = 10,
        image_size: int | None = None,
        normalization_stats: Mapping[str, Mapping[str, NormalizationValue]] | None = None,
        transform: Callable[[DenseTimeSeriesSample], DenseTimeSeriesSample] | None = None,
        s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
        num_views: int = 1,
    ) -> None:
        if not isfinite(window_years) or not isfinite(warmup_years):
            raise ValueError("Window and warmup years must be finite.")
        if not 0 <= warmup_years < window_years:
            raise ValueError("Require 0 <= warmup_years < window_years.")
        if t_end < 2 or epoch_multiplier < 1 or num_views < 1:
            raise ValueError("Require t_end >= 2, epoch_multiplier >= 1, and num_views >= 1.")
        if not sensors or len(set(sensors)) != len(sensors):
            raise ValueError("Configure at least one sensor, without duplicates.")
        if image_size is not None and image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.data_root = Path(data_root)
        self.sensors = sorted(sensors)
        self.training = training
        self.window_days = round(window_years * 365.25)
        self.warmup_days = round(warmup_years * 365.25)
        if self.window_days <= self.warmup_days:
            raise ValueError("Window duration must exceed warmup after rounding to days.")
        self.t_end = t_end
        self.epoch_multiplier = epoch_multiplier if training else 1
        self.image_size = image_size
        self.s2_interpolation_mode = s2_interpolation_mode
        self.num_views = num_views
        self.transform = transform
        self.normalization_stats = _parse_normalization_stats(
            normalization_stats, required_sensor_types=set(self.sensors)
        )
        self._warned_year_gap = False

        frames = frames.filter(pl.col("sensor").is_in([str(s) for s in self.sensors])).sort(
            ["sample_id", "date", "sensor", "t"]
        )
        annotated = (
            _filter_annotation_range(frames, labels)
            .select("sample_id", "date")
            .unique()
            .with_columns(pl.lit(True).alias("annotated"))
        )
        self.frames = targets_for_dates(
            labels,
            frames,
            disturbance_label_id_map=disturbance_label_id_map,
            revegetalisation_label_id_map=revegetalisation_label_id_map or {},
            no_disturbance_class_id=no_disturbance_class_id,
            ignored_label_codes=frozenset(ignored_label_codes or ()),
            filtered_label_codes=frozenset(filtered_label_codes or ()),
        ).join(annotated, on=["sample_id", "date"], how="left", maintain_order="left")
        self.frames_by_sample = _partition_by_sample_id(self.frames)
        self.dates_by_sample: dict[int, NDArray[np.int64]] = {}
        self.supervised_by_sample: dict[int, NDArray[np.bool_]] = {}
        self.valid_starts: dict[int, NDArray[np.int64]] = {}
        self.window_ends: dict[int, NDArray[np.int64]] = {}
        self._py_dates_by_sample: dict[int, list[date]] = {}
        self._anniversaries_by_sample: dict[int, NDArray[np.int64]] = {}
        self._sensor_codes_by_sample: dict[int, NDArray[np.int64]] = {}
        self._time_indices_by_sample: dict[int, NDArray[np.int64]] = {}
        self._target_cols_by_sample: dict[
            int,
            tuple[
                NDArray[np.int64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.int64],
                NDArray[np.bool_],
            ],
        ] = {}
        sensor_to_code = {str(sensor): idx for idx, sensor in enumerate(self.sensors)}
        for sample_id, sample_frames in self.frames_by_sample.items():
            py_dates = sample_frames["date"].to_list()
            dates = np.array([d.toordinal() for d in py_dates], dtype=np.int64)
            anniversaries = np.array(
                [_subtract_years(d, 1).toordinal() for d in py_dates], dtype=np.int64
            )
            supervised = (
                sample_frames["annotated"].fill_null(False)
                & (sample_frames["disturbance_id"] != -100)
            ).to_numpy()
            self.dates_by_sample[sample_id] = dates
            self.supervised_by_sample[sample_id] = supervised
            self._py_dates_by_sample[sample_id] = py_dates
            self._anniversaries_by_sample[sample_id] = anniversaries
            self._sensor_codes_by_sample[sample_id] = np.array(
                [sensor_to_code[s] for s in sample_frames["sensor"].to_list()], dtype=np.int64
            )
            self._time_indices_by_sample[sample_id] = (
                sample_frames["t"].to_numpy().astype(np.int64, copy=False)
            )
            self._target_cols_by_sample[sample_id] = (
                sample_frames["disturbance_id"].to_numpy().astype(np.int64, copy=False),
                sample_frames["time_since_last_event"].to_numpy().astype(np.float64, copy=False),
                sample_frames["last_event_start"].to_numpy().astype(np.float64, copy=False),
                sample_frames["last_event_end"].to_numpy().astype(np.float64, copy=False),
                sample_frames["revegetalisation_state"].to_numpy().astype(np.int64, copy=False),
                sample_frames["is_period"].to_numpy().astype(np.bool_, copy=False),
            )
            if training:
                ends = np.searchsorted(dates, dates + self.window_days, side="right")
                # At least one later date must survive warmup and have annotation.
                first_target = np.maximum(
                    np.searchsorted(dates, dates + self.warmup_days, side="left"),
                    np.searchsorted(dates, dates, side="right"),
                )
                prefix = np.concatenate(([0], np.cumsum(supervised)))
                valid = (
                    (dates + self.window_days <= dates[-1])
                    & (ends - np.arange(len(dates)) >= t_end)
                    & (prefix[ends] > prefix[first_target])
                )
                self.valid_starts[sample_id] = np.flatnonzero(valid)
                self.window_ends[sample_id] = ends
        self.sample_ids = [
            sample_id
            for sample_id in self.frames_by_sample
            if not training or self.valid_starts[sample_id].size
        ]
        if training:
            excluded = len(self.frames_by_sample) - len(self.sample_ids)
            if excluded:
                warnings.warn(
                    f"Excluded {excluded} sites without eligible dense training windows.",
                    stacklevel=2,
                )

        # Count each compact disturbance class once per eligible training site,
        # including every event class at sites with multiple disturbances.
        labels_by_sample = _partition_by_sample_id(labels)
        excluded_codes = set(ignored_label_codes or ()) | set(filtered_label_codes or ())
        self.site_classes: dict[int, set[int]] = {}
        for sample_id in self.sample_ids:
            site_labels = labels_by_sample.get(sample_id, labels.head(0))
            classes = {
                disturbance_label_id_map[code]
                for code in site_labels["label"]
                if code in disturbance_label_id_map and code not in excluded_codes
            }
            self.site_classes[sample_id] = classes or {no_disturbance_class_id}

    def __len__(self) -> int:
        """Return site/view visits, including the training epoch multiplier."""
        return len(self.sample_ids) * self.num_views * self.epoch_multiplier

    def sampling_weights(self, alpha: float) -> torch.Tensor:
        """Weight each site visit by its rarest class's inverse site frequency."""
        if not isfinite(alpha) or alpha < 0:
            raise ValueError("importance_sampling_alpha must be finite and non-negative.")
        counts = Counter(c for classes in self.site_classes.values() for c in classes)
        weights = [
            max(counts[c] ** -alpha for c in self.site_classes[sample_id])
            for sample_id in self.sample_ids
        ]
        return torch.tensor(weights, dtype=torch.double).repeat(
            self.num_views * self.epoch_multiplier
        )

    def __getitem__(self, index: int) -> DenseTimeSeriesSample:
        """Sample metadata first, then read only retained image arrays."""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        site_count = len(self.sample_ids)
        sample_id = self.sample_ids[index % site_count]
        view_index = (index // site_count) % self.num_views
        dates = self.dates_by_sample[sample_id]
        eligible = self.supervised_by_sample[sample_id]
        if self.training:
            generator = current_fetch_generator()
            starts = self.valid_starts[sample_id]
            start_idx = (
                torch.randint(len(starts), (), generator=generator).item()
                if generator is not None
                else torch.randint(len(starts), ()).item()
            )
            start = int(starts[start_idx])
            end = int(self.window_ends[sample_id][start])
            eligible = eligible & (dates >= dates[start] + self.warmup_days)
            eligible = eligible & (dates > dates[start])
            while True:
                perm = (
                    torch.randperm(end - start - 1, generator=generator)
                    if generator is not None
                    else torch.randperm(end - start - 1)
                )
                selected = (
                    torch.cat((torch.tensor([start]), perm[: self.t_end - 1] + start + 1))
                    .sort()
                    .values.numpy()
                )
                if eligible[selected].any():
                    break
        else:
            selected = np.arange(len(dates))
            eligible = eligible & (dates >= dates[0] + self.warmup_days)

        retained_dates = dates[selected]
        retained_anniversaries = self._anniversaries_by_sample[sample_id][selected]
        partners = _prior_year_indices(retained_dates, retained_anniversaries)
        supervised = eligible[selected] & (partners >= 0)
        if supervised.any() and not self._warned_year_gap:
            positions = np.flatnonzero(supervised)
            gaps = np.abs(retained_dates[partners[positions]] - retained_anniversaries[positions])
            if (gaps > 30).any():
                warnings.warn(
                    f"Prior-year matches exceed 30 days from the anniversary: "
                    f"site {sample_id}, {(gaps > 30).sum()} dates, maximum {gaps.max()} days. "
                    "Further match warnings are suppressed in this dataset worker.",
                    stacklevel=2,
                )
                self._warned_year_gap = True

        py_dates = self._py_dates_by_sample[sample_id]
        retained_sensor_codes = self._sensor_codes_by_sample[sample_id][selected]
        retained_time_indices = self._time_indices_by_sample[sample_id][selected]
        series: dict[str, TimeSeries] = {}
        sensor_ids = torch.from_numpy(retained_sensor_codes.copy())
        sensor_indices = torch.empty(len(selected), dtype=torch.long)
        with open_patch_group(self.data_root, sample_id) as patch_store:
            for sensor_id, sensor in enumerate(self.sensors):
                positions = np.flatnonzero(retained_sensor_codes == sensor_id)
                time_indices = retained_time_indices[positions].tolist()
                values = load_sensor_arrays(
                    patch_store=patch_store,
                    sensor=sensor,
                    time_indices=time_indices,
                    image_size=self.image_size,
                    s2_interpolation_mode=self.s2_interpolation_mode,
                    view_index=view_index,
                )
                if stats := self.normalization_stats.get(sensor):
                    stats.apply_inplace(values)
                sel_indices = selected[positions]
                series[str(sensor)] = TimeSeries(
                    dates=[py_dates[int(i)] for i in sel_indices], values=values
                )
                sensor_indices[positions] = torch.arange(len(positions))

        sup_indices = selected[supervised]
        d_ids, t_since, l_start, l_end, reveg, is_per = self._target_cols_by_sample[sample_id]
        targets = [
            {
                "disturbance_id": int(d_ids[idx]),
                "time_since_last_event": float(t_since[idx]),
                "last_event_start": float(l_start[idx]),
                "last_event_end": float(l_end[idx]),
                "revegetalisation_state": int(reveg[idx]),
                "is_period": bool(is_per[idx]),
            }
            for idx in sup_indices
        ]
        sample = DenseTimeSeriesSample(
            sample_id=sample_id,
            sensors=series,
            dates=torch.from_numpy(retained_dates),
            sensor_ids=sensor_ids,
            sensor_indices=sensor_indices,
            prior_year_indices=torch.from_numpy(partners),
            supervision_mask=torch.from_numpy(supervised),
            targets=targets,
        )
        return self.transform(sample) if self.transform is not None else sample


def _prior_year_indices(
    dates: NDArray[np.int64],
    anniversaries: NDArray[np.int64] | None = None,
) -> NDArray[np.int64]:
    if anniversaries is None:
        anniversaries = np.array(
            [_subtract_years(date.fromordinal(int(ordinal)), 1).toordinal() for ordinal in dates],
            dtype=np.int64,
        )
    earlier = np.searchsorted(dates, dates, side="left") - 1
    insertion = np.searchsorted(dates, anniversaries, side="left")
    left = np.clip(insertion - 1, 0, np.maximum(earlier, 0))
    right = np.clip(insertion, 0, np.maximum(earlier, 0))
    nearest = np.where(
        np.abs(dates[left] - anniversaries) <= np.abs(dates[right] - anniversaries), left, right
    )
    # Resolve equal-date ties to the first acquisition, ordered S1 then S2.
    nearest = np.searchsorted(dates, dates[nearest], side="left")
    return np.where(earlier >= 0, nearest, -1).astype(np.int64)
