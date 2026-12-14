from io import StringIO

import pytest

from evals.retrieval.collaborative import neighbors, read_ratings


def test_agreement_disagreement_and_shrinkage():
    rows = [
        ("a", 1, 10),
        ("a", 2, 10),
        ("a", 3, 1),
        ("a", 4, 10),
        ("a", 5, 10),
        ("b", 1, 1),
        ("b", 2, 1),
        ("b", 3, 10),
        ("b", 5, 10),
    ]
    result = neighbors(iter(rows), 1, min_support=2, shrinkage=2)
    assert result["neighbors"] == [
        {"id": 2, "similarity": 0.5, "support": 2, "agree": 2, "disagree": 0},
        {"id": 5, "similarity": 0, "support": 2, "agree": 1, "disagree": 1},
        {"id": 3, "similarity": -0.5, "support": 2, "agree": 0, "disagree": 2},
    ]


def test_skip_high_degree_users_and_implicit_rows():
    rows = read_ratings(
        StringIO(
            "user_id,anime_id,rating\nalpha,1,10\nalpha,2,3\nalpha,3,9\nbeta,2,10\nbeta,1,-1\ncharlie,1,\ncharlie,2,5\n"
        )
    )
    result = neighbors(rows, 1, max_degree=2)
    assert result["neighbors"] == []
    assert result["stats"] == {
        "explicit": 5,
        "missing": 1,
        "implicit": 1,
        "over_cap": 1,
    }
    assert "alpha" not in str(result)


def test_ties_and_order():
    rows = [(user, i, 8) for user in ("a", "b", "c", "d", "e") for i in (1, 3, 2)]
    assert neighbors(rows, 1, limit=1)["neighbors"][0]["id"] == 2
    with pytest.raises(ValueError, match="sorted"):
        neighbors(reversed(rows), 1)
    with pytest.raises(ValueError, match="duplicate"):
        neighbors([rows[0], rows[0]], 1)


@pytest.mark.parametrize("bad", [0, 11, -2, True, 1.5])
def test_invalid_ratings(bad):
    with pytest.raises(ValueError):
        neighbors([("a", 1, bad)], 1)


def test_cli_does_not_echo_rows(tmp_path):
    import json
    import subprocess
    import sys

    path = tmp_path / "synthetic.csv"
    command = [
        sys.executable,
        "-m",
        "evals.retrieval.collaborative",
        str(path),
        "--seed",
        "1",
        "--min-support",
        "2",
    ]
    header = "user_id,anime_id,rating\n"
    path.write_text(
        header + "private-1,1,8\nprivate-1,2,9\nprivate-2,1,2\nprivate-2,2,1\n"
    )
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "private-" not in result.stdout + result.stderr
    assert json.loads(result.stdout)["neighbors"][0]["support"] == 2
    path.write_text(header + "private-1,1,invalid\n")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode and "private-" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "options",
    [{"min_support": 1}, {"limit": 0}, {"max_degree": 1}, {"shrinkage": float("nan")}],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        neighbors([], 1, **options)


def test_user_center_ignores_neutral_and_short_profiles():
    rows = [
        ("a", 1, 10),
        ("a", 2, 6),
        ("a", 3, 8),
        ("b", 1, 10),
        ("b", 2, 6),
        ("b", 3, 8),
        ("c", 1, 10),
        ("c", 2, 10),
    ]
    result = neighbors(rows, 1, min_support=2, center="user", shrinkage=0)
    assert result["neighbors"] == [
        {"id": 2, "similarity": -1, "support": 2, "agree": 0, "disagree": 2}
    ]
    with pytest.raises(ValueError):
        neighbors([], 1, center="invalid")
