import os

from cvr.__main__ import load_dotenv


def test_load_dotenv_reads_file_without_overriding(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nexport CVR_TEST_A='one'\nCVR_TEST_B=two\n", encoding="utf-8")
    monkeypatch.delenv("CVR_TEST_A", raising=False)
    monkeypatch.setenv("CVR_TEST_B", "already-set")
    load_dotenv(env)
    assert os.environ["CVR_TEST_A"] == "one"
    assert os.environ["CVR_TEST_B"] == "already-set"
