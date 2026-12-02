"""Check the BIRD layout writer, its knowledge files and the dev tool options on made-up data."""

import json
import sqlite3

from interactive_text2sql import bird_layout, bird_tasks, overlap_check

DESCRIPTION = (
    "original_column_name,column_name,column_description,data_format,value_description\n"
    "id,,Unique id of the shop,integer,\n"
    'tier,membership tier,"Tier of the shop,\n kept for loyalty",text,gold or silver\n'
    "ghost,,A column the database does not have,text,\n"
    # BIRD lists some columns with no text at all
    "notes,,,,\n"
)


def make_database(root, journal_mode="DELETE"):
    folder = root / "shops"
    (folder / "database_description").mkdir(parents=True)
    conn = sqlite3.connect(folder / "shops.sqlite")
    conn.execute(f"PRAGMA journal_mode = {journal_mode}")
    conn.execute("CREATE TABLE Shop (id INTEGER PRIMARY KEY, tier TEXT, notes TEXT)")
    rows = [(i, "gold", "x" * 80 if i == 1 else None) for i in range(1, 6)]
    conn.executemany("INSERT INTO Shop VALUES (?, ?, ?)", rows)
    conn.commit()
    # Moves a WAL database's rows into the main file, and does nothing in the other modes
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    # BIRD names description files after tables, not always in the same case, and not always UTF-8
    (folder / "database_description" / "shop.csv").write_bytes(DESCRIPTION.encode("cp1252"))
    (folder / "database_description" / "orphan.csv").write_text("original_column_name\nx\n")
    return folder


def test_convert_writes_the_three_files_the_runner_reads(tmp_path):
    make_database(tmp_path / "src")

    (summary,) = bird_layout.convert(tmp_path / "src", tmp_path / "out")

    folder = tmp_path / "out" / "shops"
    assert sorted(p.name for p in folder.iterdir()) == [
        "shops.sqlite",
        "shops_column_meaning_base.json",
        "shops_kb.jsonl",
        "shops_schema.txt",
    ]
    assert (folder / "shops_kb.jsonl").read_text() == ""
    assert summary["knowledge_entries"] == 0
    assert summary["described"] == 2 and summary["columns"] == 3
    assert summary["undescribed"] == 1
    assert summary["unmatched_files"] == ["orphan.csv"]
    assert summary["unmatched_columns"] == 1


def test_a_wal_database_converts_and_gets_no_side_files(tmp_path):
    source = make_database(tmp_path / "src", journal_mode="WAL")
    # BIRD ships card_games in WAL mode with no side files, and some SQLite builds keep them
    for side in source.glob("shops.sqlite-*"):
        side.unlink()
    assert source.joinpath("shops.sqlite").read_bytes()[18:20] == b"\x02\x02"

    (summary,) = bird_layout.convert(tmp_path / "src", tmp_path / "out")

    assert summary["described"] == 2
    assert sorted(p.name for p in source.iterdir()) == ["database_description", "shops.sqlite"]


def test_schema_has_each_create_statement_and_three_cut_rows(tmp_path):
    make_database(tmp_path / "src")
    bird_layout.convert(tmp_path / "src", tmp_path / "out")

    schema = (tmp_path / "out" / "shops" / "shops_schema.txt").read_text()

    assert schema.startswith("CREATE TABLE Shop (id INTEGER PRIMARY KEY, tier TEXT, notes TEXT);")
    assert "First 3 rows:" in schema
    assert "x" * 37 + "..." in schema and "x" * 41 not in schema
    rows = schema.split("First 3 rows:\n", 1)[1].split("\n...")[0].splitlines()
    assert len(rows) == 4  # the header and three rows


def test_column_meanings_use_the_database_names_and_one_line_text(tmp_path):
    make_database(tmp_path / "src")
    bird_layout.convert(tmp_path / "src", tmp_path / "out")

    path = tmp_path / "out" / "shops" / "shops_column_meaning_base.json"
    meanings = json.loads(path.read_text())

    assert meanings == {
        "shops|Shop|id": "Explanation: Unique id of the shop. Data format: integer.",
        "shops|Shop|tier": (
            "Full name: membership tier. Explanation: Tier of the shop, kept for loyalty. "
            "Data format: text. Values: gold or silver."
        ),
    }


def test_rerunning_keeps_the_database_and_leaves_the_source_unchanged(tmp_path):
    source = make_database(tmp_path / "src") / "shops.sqlite"
    before = source.read_bytes()

    bird_layout.convert(tmp_path / "src", tmp_path / "out")
    (summary,) = bird_layout.convert(tmp_path / "src", tmp_path / "out")

    assert summary["placed"] in {"linked", "copied"}
    assert source.read_bytes() == before
    assert (tmp_path / "out" / "shops" / "shops.sqlite").read_bytes() == before


def test_converting_keeps_a_knowledge_base_the_task_build_wrote(tmp_path):
    make_database(tmp_path / "src")
    examples = [
        {"db_id": "shops", "question": "Q?", "evidence": "gold refers to tier = 'gold'", "SQL": "1"}
    ]
    (tmp_path / "train.json").write_text(json.dumps(examples))
    bird_layout.convert(tmp_path / "src", tmp_path / "out")
    bird_tasks.main(["build", str(tmp_path / "train.json"), str(tmp_path / "out" / "tasks.jsonl")])

    (summary,) = bird_layout.convert(tmp_path / "src", tmp_path / "out")

    (entry,) = map(json.loads, (tmp_path / "out" / "shops" / "shops_kb.jsonl").open())
    assert entry["knowledge"] == "gold" and entry["definition"] == "tier = 'gold'"
    assert summary["knowledge_entries"] == 1


def test_task_ids_take_the_prefix_given(tmp_path):
    examples = [{"db_id": "shops", "question": "How many gold shops?", "evidence": "", "SQL": "1"}]
    source = tmp_path / "dev.json"
    source.write_text(json.dumps(examples))
    out = tmp_path / "tasks.jsonl"

    assert bird_tasks.main(["build", str(source), str(out), "--prefix", "bird_dev"]) == 0

    task = json.loads(out.read_text())
    assert task["instance_id"] == "bird_dev_0"
    assert task["source"]["dataset"] == "bird_dev"


def test_overlap_items_take_the_prefix_given(tmp_path):
    source = tmp_path / "dev.json"
    source.write_text(json.dumps([{"db_id": "shops", "question": "Q?", "SQL": "SELECT 1"}]))

    (item,) = overlap_check.bird_items(source, "bird_dev")

    assert (item.id, item.database) == ("bird_dev_0", "shops")
