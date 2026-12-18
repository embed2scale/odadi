from datetime import date

import torch
from lightning.fabric.utilities.apply_func import move_data_to_device

from src.data.components.collate import collate_disfor
from src.data.components.sample import Sample, SensorTimeSeries, TimeSeries


def _item(
    *,
    sample_id: int,
    dates: list[date],
    values: list[float],
    target: tuple[int, float, float, float, int, bool],
) -> dict[str, object]:
    timeseries = TimeSeries(
        dates=dates,
        values=torch.tensor(values).reshape(-1, 1, 1, 1),
    )
    return {
        "sample": Sample(
            sample_id=sample_id,
            target_date=date(2021, 1, sample_id),
            sensors={
                "s1": SensorTimeSeries(
                    recent=timeseries,
                    yearly=[timeseries],
                )
            },
            target_sensor="s1",
        ),
        "target": {
            "disturbance_id": target[0],
            "time_since_last_event": target[1],
            "last_event_start": target[2],
            "last_event_end": target[3],
            "revegetalisation_state": target[4],
            "is_period": target[5],
        },
    }


def test_collate_disfor_pads_time_series_and_batches_targets() -> None:
    first_date = date(2020, 12, 30)
    second_date = date(2020, 12, 31)

    batch = collate_disfor(
        [
            _item(
                sample_id=1,
                dates=[first_date],
                values=[1.0],
                target=(2, 4.0, -6.0, -4.0, 1, True),
            ),
            _item(
                sample_id=2,
                dates=[first_date, second_date],
                values=[5.0, 6.0],
                target=(3, 9.0, -11.0, -9.0, 0, False),
            ),
        ]
    )

    recent = batch.samples.sensors["s1"].recent
    assert batch.batch_size == 2
    assert batch.samples.sample_ids.tolist() == [1, 2]
    assert batch.samples.target_dates.tolist() == [
        date(2021, 1, 1).toordinal(),
        date(2021, 1, 2).toordinal(),
    ]
    assert batch.samples.target_sensors == ["s1", "s1"]
    assert recent.values.shape == (2, 2, 1, 1, 1)
    assert recent.values[:, :, 0, 0, 0].tolist() == [[1.0, 0.0], [5.0, 6.0]]
    assert recent.dates.tolist() == [
        [first_date.toordinal(), 0],
        [first_date.toordinal(), second_date.toordinal()],
    ]
    assert recent.valid_mask.tolist() == [[True, False], [True, True]]
    assert batch.samples.sensors["s1"].yearly[0].valid_mask.tolist() == [
        [True, False],
        [True, True],
    ]
    assert batch.targets.disturbance_ids.tolist() == [2, 3]
    assert batch.targets.time_since_last_event.tolist() == [4.0, 9.0]
    assert batch.targets.last_event_starts.tolist() == [-6.0, -11.0]
    assert batch.targets.last_event_ends.tolist() == [-4.0, -9.0]
    assert batch.targets.revegetalisation_states.tolist() == [1, 0]
    assert batch.targets.is_period.tolist() == [True, False]
    moved = move_data_to_device(batch, "cpu")
    assert moved.samples.sensors["s1"].recent.values.device.type == "cpu"


def test_collate_disfor_keeps_empty_date_tensors_integer_typed() -> None:
    batch = collate_disfor(
        [
            _item(
                sample_id=1,
                dates=[],
                values=[],
                target=(0, 0.0, 0.0, 0.0, 0, False),
            ),
            _item(
                sample_id=2,
                dates=[],
                values=[],
                target=(0, 0.0, 0.0, 0.0, 0, False),
            ),
        ]
    )

    recent = batch.samples.sensors["s1"].recent
    assert recent.dates.dtype == torch.long
    assert recent.dates.shape == (2, 0)
