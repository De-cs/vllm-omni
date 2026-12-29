"""Export the two rank-0 torch_npu captures in a completed profile folder."""
import argparse
import shutil
from pathlib import Path


def main():
    from torch_npu.profiler.profiler import analyse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=["backbone", "refiner", "both"], default="both")
    args = parser.parse_args()
    assert (args.source / "rc").read_text().strip() == "0"
    for stage in (["backbone", "refiner"] if args.stage == "both" else [args.stage]):
        dest = args.out / stage
        dest.mkdir(exist_ok=False, parents=True)
        folder = args.source / ("profile-" + stage)
        assert folder.is_dir()
        analyse(str(folder.resolve()), max_process_number=4)
        for name in ["kernel_details.csv", "trace_view.json", "op_statistic.csv"]:
            source = list(folder.rglob("ASCEND_PROFILER_OUTPUT/" + name))
            assert len(source) == 1, (name, len(source))
            shutil.copyfile(source[0], dest / name)
            print(stage, name, (dest / name).stat().st_size, flush=True)


if __name__ == "__main__":
    main()
