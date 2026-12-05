import json
from understanding_adam.experiments import run_experiments


def test_complete_smoke_pipeline(tmp_path):
    summary=run_experiments(tmp_path,"smoke")
    assert len(summary["rates"])==3
    assert len(summary["phase"])==4
    assert len(list((tmp_path/"figures").glob("*.svg")))==12
    assert json.loads((tmp_path/"results"/"summary.json").read_text())["engine"].startswith("Python")
