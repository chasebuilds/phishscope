import json

from phishscope.cli import main
from phishscope.explain import contributions
from phishscope.model import PhishModel


def test_train_then_explain(tmp_path, capsys):
    model = tmp_path / "m.pkl"
    assert main(["train", "--synthetic", "600", "--model", str(model)]) == 0
    capsys.readouterr()
    assert main(["explain", "hxxp://paypal[.]com[.]login-verify[.]example[.]com/x", "--model", str(model)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("score ") and "top reasons" in out

    assert main(["explain", "https://www.example.org", "--model", str(model), "--json", "--top", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert 0 <= payload["score"] <= 1 and len(payload["reasons"]) == 3


def test_contributions_cover_every_feature(tmp_path):
    main(["train", "--synthetic", "400", "--model", str(tmp_path / "m.pkl")])
    m = PhishModel.load(tmp_path / "m.pkl")
    p, c = contributions(m, "http://198.51.100.4/login")
    assert 0 <= p <= 1 and {d["feature"] for d in c} == set(m.names)


def test_eval_writes_report(tmp_path):
    out = tmp_path / "rep"
    assert main(["eval", "--synthetic", "600", "--out", str(out), "--model", str(tmp_path / "none.pkl")]) == 0
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html and "hxxp" in html and "<img" not in html
